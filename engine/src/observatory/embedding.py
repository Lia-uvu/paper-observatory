from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import urllib.request
from collections.abc import Callable

from .config import InstanceConfig


EmbeddingProvider = Callable[[list[str]], list[list[float]]]


def item_text(headline: str, content: str) -> str:
    return f"{headline.strip()}\n\n{content.strip()}".strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def local_provider(instance: InstanceConfig) -> EmbeddingProvider:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "local embedding requires torch and transformers; install requirements.txt in .venv"
        ) from exc

    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    model_name = instance.embedding_model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    sep = tokenizer.sep_token or " "

    def embed(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        formatted: list[str] = []
        for t in texts:
            if "\n\n" in t:
                head, body = t.split("\n\n", 1)
                formatted.append(f"{head}{sep}{body}".strip())
            else:
                formatted.append(t)
        with torch.no_grad():
            inputs = tokenizer(
                formatted,
                padding=True,
                truncation=True,
                return_tensors="pt",
                return_token_type_ids=False,
                max_length=512,
            ).to(device)
            outputs = model(**inputs)
            cls_vecs = outputs.last_hidden_state[:, 0, :].detach().cpu().tolist()
        return [[float(v) for v in row] for row in cls_vecs]

    return embed


def api_provider(instance: InstanceConfig) -> EmbeddingProvider:
    base = os.environ.get(instance.embedding_api_base_env, "").rstrip("/")
    key = os.environ.get(instance.embedding_api_key_env, "")
    if not base or not key:
        raise RuntimeError(
            "tree building needs an embeddings endpoint; set "
            f"{instance.embedding_api_base_env} and {instance.embedding_api_key_env}"
        )

    def embed(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        req = urllib.request.Request(
            f"{base}/embeddings",
            data=json.dumps(
                {"model": instance.embedding_model, "input": texts},
                ensure_ascii=False,
            ).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
        )
        with urllib.request.urlopen(req, timeout=180) as response:
            payload = json.loads(response.read())
        rows = sorted(payload["data"], key=lambda row: int(row.get("index", 0)))
        vectors = [[float(value) for value in row["embedding"]] for row in rows]
        if len(vectors) != len(texts):
            raise RuntimeError(
                f"embedding endpoint returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        return vectors

    return embed


def cached_embeddings(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    rows: list[sqlite3.Row],
    *,
    provider: EmbeddingProvider | None = None,
    embedded_at: str,
    batch_size: int = 32,
) -> dict[str, list[float]]:
    """Return current title+abstract embeddings, refreshing only stale/missing rows."""
    model = instance.embedding_model
    texts = {
        str(row["item_id"]): item_text(str(row["headline"]), str(row["content"]))
        for row in rows
    }
    hashes = {item_id: content_hash(text) for item_id, text in texts.items()}
    cached: dict[str, list[float]] = {}
    if texts:
        placeholders = ",".join("?" for _ in texts)
        for row in conn.execute(
            f"""
            SELECT item_id, content_hash, vector_json
            FROM item_embeddings
            WHERE model = ? AND item_id IN ({placeholders})
            """,
            (model, *texts),
        ).fetchall():
            item_id = str(row["item_id"])
            if str(row["content_hash"]) == hashes[item_id]:
                cached[item_id] = [float(value) for value in json.loads(row["vector_json"])]

    missing = [item_id for item_id in texts if item_id not in cached]
    if missing and provider is None:
        if instance.embedding_backend == "local":
            provider = local_provider(instance)
        else:
            provider = api_provider(instance)
    assert provider is not None or not missing
    for start in range(0, len(missing), batch_size):
        batch_ids = missing[start : start + batch_size]
        vectors = provider([texts[item_id] for item_id in batch_ids])
        if len(vectors) != len(batch_ids):
            raise RuntimeError("embedding provider returned the wrong batch size")
        for item_id, vector in zip(batch_ids, vectors, strict=True):
            if not vector:
                raise RuntimeError(f"embedding provider returned an empty vector for {item_id}")
            cached[item_id] = vector
            conn.execute(
                """
                INSERT INTO item_embeddings(item_id, model, content_hash, vector_json, embedded_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(item_id, model) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    vector_json = excluded.vector_json,
                    embedded_at = excluded.embedded_at
                """,
                (item_id, model, hashes[item_id], json.dumps(vector), embedded_at),
            )
    return cached
