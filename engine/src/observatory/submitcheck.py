from __future__ import annotations

import math
import re


TOKEN_SLACK = 1.1
ALLOWED_KEYS = {"report", "item_status"}
ALLOWED_STATUSES = {"candidate", "included", "excluded"}
_CJK = re.compile(r"[　-〿㐀-䶿一-鿿豈-﫿＀-￯]")


def estimate_tokens(text: str) -> int:
    cjk = len(_CJK.findall(text))
    return cjk + math.ceil((len(text) - cjk) / 4)


def check(
    data: object,
    *,
    known_item_ids: set[str],
    max_tokens: int,
) -> list[str]:
    if not isinstance(data, dict):
        return ["submission must be a JSON object"]
    errors: list[str] = []
    unknown = set(data) - ALLOWED_KEYS
    if unknown:
        errors.append(f"unknown fields: {', '.join(sorted(unknown))}")
    report = data.get("report")
    if not isinstance(report, str) or not report.strip():
        errors.append("report is missing or empty")
    else:
        tokens = estimate_tokens(report)
        allowed = int(max_tokens * TOKEN_SLACK)
        if tokens > allowed:
            errors.append(
                f"report is about {tokens} tokens; limit is {max_tokens} "
                f"(validator slack {allowed})"
            )
        lowered = report.lower()
        if "watchlist" in lowered or "下周观察" in report:
            errors.append("reports must not contain predictions or a watchlist")
        if "weekly domain tree (model-only)" in lowered:
            errors.append("the model-only tree map must not be copied into the user report")

    changes = data.get("item_status", [])
    if not isinstance(changes, list):
        errors.append("item_status must be an array")
        changes = []
    seen: set[str] = set()
    for index, change in enumerate(changes):
        where = f"item_status[{index}]"
        if not isinstance(change, dict):
            errors.append(f"{where} must be an object")
            continue
        item_id = change.get("item_id")
        status = change.get("status")
        if item_id not in known_item_ids:
            errors.append(f"{where} has unknown item_id {item_id!r}")
        elif item_id in seen:
            errors.append(f"{where} repeats item_id {item_id!r}")
        else:
            seen.add(str(item_id))
        if status not in ALLOWED_STATUSES:
            errors.append(f"{where} status must be candidate, included, or excluded")
        unknown_change = set(change) - {"item_id", "status"}
        if unknown_change:
            errors.append(f"{where} has unknown fields: {', '.join(sorted(unknown_change))}")
    return errors
