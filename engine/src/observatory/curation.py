from __future__ import annotations

import json
import os
import shutil
import sqlite3
import stat
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import DomainConfig, InstanceConfig
from .submitcheck import check


ENGINE_ROOT = Path(__file__).resolve().parents[2]
MINIMAL_INSTRUCTIONS = ENGINE_ROOT / "prompts" / "minimal-instructions.txt"


@dataclass(frozen=True)
class CurationResult:
    run_id: str
    report_path: Path
    report_chars: int
    status_updates: int


_SUBMIT_TEMPLATE = '''#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, {src!r})
from observatory.submitcheck import check

ROOT = Path(__file__).resolve().parent

def main() -> int:
    if len(sys.argv) != 2:
        print("usage: ./submit draft.json", file=sys.stderr)
        return 2
    draft = Path(sys.argv[1])
    if not draft.is_absolute():
        draft = ROOT / draft
    try:
        data = json.loads(draft.read_text(encoding="utf-8"))
        known = set(json.loads((ROOT / "known-items.json").read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        print(f"FAIL: {{exc}}")
        return 1
    errors = check(data, known_item_ids=known, max_tokens={max_tokens})
    if errors:
        print("FAIL:")
        for error in errors:
            print(f"- {{error}}")
        return 1
    target = ROOT / "submission.json"
    temp = ROOT / ".submission.json.tmp"
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    os.replace(temp, target)
    print("PASS")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def export_workbench(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    snapshot_at: str,
    body: str,
) -> Path:
    date = snapshot_at[:10]
    dest = instance.root / "data" / "curator" / date / domain.domain_id
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "workbench.md").write_text(body.rstrip() + "\n", encoding="utf-8")
    shutil.copy2(instance.curator_contract, dest / "contract.md")
    known_items = [
        str(row["item_id"])
        for row in conn.execute(
            "SELECT item_id FROM domain_items WHERE domain_id = ? ORDER BY item_id",
            (domain.domain_id,),
        ).fetchall()
    ]
    (dest / "known-items.json").write_text(
        json.dumps(known_items, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    submit = dest / "submit"
    submit.write_text(
        _SUBMIT_TEMPLATE.format(
            src=str((ENGINE_ROOT / "src").resolve()),
            max_tokens=instance.report_max_tokens,
        ),
        encoding="utf-8",
    )
    submit.chmod(submit.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (dest / "submission.json").unlink(missing_ok=True)
    return dest


def _codex_command(instance: InstanceConfig, workbench: Path) -> list[str]:
    executable = os.environ.get("OBSERVATORY_CODEX_BIN") or shutil.which("codex")
    if not executable:
        raise RuntimeError("codex executable not found; set OBSERVATORY_CODEX_BIN")
    return [
        executable,
        "exec",
        "-c",
        f"model_instructions_file={json.dumps(str(MINIMAL_INSTRUCTIONS.resolve()))}",
        "--model",
        instance.curator_model,
        "-c",
        f'model_reasoning_effort="{instance.curator_reasoning_effort}"',
        "-c",
        "tools.web_search=false",
        "-c",
        "tools.image_gen=false",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "--ephemeral",
        "-C",
        str(workbench),
        "-",
    ]


def _prompt(instance: InstanceConfig, domain: DomainConfig, snapshot_at: str) -> str:
    return f"""Curate the {domain.name} observation report for {snapshot_at}.

Read `contract.md` completely, then read `workbench.md`. The workbench is the
current-window source material and contains a model-only tree/change section.
Do not read any previous report. Follow the evidence and output rules in the
contract. When ready, write `draft.json` and run `./submit draft.json`; revise
until it returns PASS. A normal final chat response is not a submission.

Instance item vocabulary: singular={instance.item_singular}, plural={instance.item_plural}.
"""


def _read_submission(
    path: Path,
    *,
    known_item_ids: set[str],
    max_tokens: int,
) -> dict:
    if not path.exists():
        raise RuntimeError("curator produced no submission.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"curator submission is unreadable: {exc}") from exc
    errors = check(data, known_item_ids=known_item_ids, max_tokens=max_tokens)
    if errors:
        raise RuntimeError("curator submission failed validation: " + "; ".join(errors))
    return data


def _write_outputs_atomically(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    snapshot_at: str,
    since_at: str,
    created_at: str,
    submission: dict,
) -> tuple[Path, int]:
    report = str(submission["report"]).strip()
    date = snapshot_at[:10]
    target_dir = instance.root / "reports" / domain.domain_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{date}.md"
    temp = target_dir / f".{date}.{uuid.uuid4().hex}.tmp"
    temp.write_text(report + "\n", encoding="utf-8")
    old_content = target.read_bytes() if target.exists() else None
    updates = 0
    try:
        conn.execute("BEGIN")
        for change in submission.get("item_status", []):
            cursor = conn.execute(
                """
                UPDATE domain_items SET status = ?
                WHERE domain_id = ? AND item_id = ?
                """,
                (change["status"], domain.domain_id, change["item_id"]),
            )
            updates += cursor.rowcount
        report_id = f"{domain.domain_id}:{date}"
        conn.execute(
            """
            INSERT INTO weekly_reports(
                report_id, domain_id, since_at, until_at, body, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(report_id) DO UPDATE SET
                since_at = excluded.since_at,
                until_at = excluded.until_at,
                body = excluded.body,
                created_at = excluded.created_at
            """,
            (report_id, domain.domain_id, since_at, snapshot_at, report, created_at),
        )
        os.replace(temp, target)
        conn.commit()
    except Exception:
        conn.rollback()
        temp.unlink(missing_ok=True)
        if old_content is None:
            target.unlink(missing_ok=True)
        else:
            restore = target.with_name(f".{target.name}.restore")
            restore.write_bytes(old_content)
            os.replace(restore, target)
        raise
    return target, updates


def run_curator(
    conn: sqlite3.Connection,
    instance: InstanceConfig,
    domain: DomainConfig,
    *,
    snapshot_at: str,
    since_at: str,
    workbench_body: str,
) -> CurationResult:
    dest = export_workbench(
        conn,
        instance,
        domain,
        snapshot_at=snapshot_at,
        body=workbench_body,
    )
    prompt = _prompt(instance, domain, snapshot_at)
    run_id = str(uuid.uuid4())
    started_at = _utc_now()
    conn.execute(
        """
        INSERT INTO curation_runs(
            run_id, domain_id, snapshot_at, started_at, status, model, prompt
        ) VALUES (?, ?, ?, ?, 'running', ?, ?)
        """,
        (run_id, domain.domain_id, snapshot_at, started_at, instance.curator_model, prompt),
    )
    conn.commit()
    command = _codex_command(instance, dest)
    stdout = ""
    stderr = ""
    try:
        for attempt, delay in enumerate((0, 10), start=1):
            if delay:
                time.sleep(delay)
            result = subprocess.run(
                command,
                input=prompt,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=instance.curator_timeout_seconds,
                cwd=dest,
                check=False,
            )
            stdout += f"\n[attempt {attempt}]\n{result.stdout}"
            stderr += f"\n[attempt {attempt}]\n{result.stderr}"
            if (dest / "submission.json").exists():
                break
        known = set(json.loads((dest / "known-items.json").read_text(encoding="utf-8")))
        submission = _read_submission(
            dest / "submission.json",
            known_item_ids=known,
            max_tokens=instance.report_max_tokens,
        )
        created_at = _utc_now()
        report_path, updates = _write_outputs_atomically(
            conn,
            instance,
            domain,
            snapshot_at=snapshot_at,
            since_at=since_at,
            created_at=created_at,
            submission=submission,
        )
        conn.execute(
            """
            UPDATE curation_runs
            SET finished_at = ?, status = 'success', stdout = ?, stderr = ?,
                submission_json = ?
            WHERE run_id = ?
            """,
            (
                _utc_now(),
                stdout,
                stderr,
                json.dumps(submission, ensure_ascii=False),
                run_id,
            ),
        )
        conn.commit()
        return CurationResult(run_id, report_path, len(submission["report"]), updates)
    except Exception as exc:
        conn.rollback()
        conn.execute(
            """
            UPDATE curation_runs
            SET finished_at = ?, status = 'error', stdout = ?, stderr = ?, error = ?
            WHERE run_id = ?
            """,
            (_utc_now(), stdout, stderr, str(exc), run_id),
        )
        conn.commit()
        raise
