from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class TopicRule:
    tag: str
    patterns: tuple[re.Pattern[str], ...]
    context_patterns: tuple[re.Pattern[str], ...] = ()


def compile_rules(
    raw_rules: list[tuple[str, tuple[str, ...], tuple[str, ...]]],
) -> list[TopicRule]:
    return [
        TopicRule(
            tag=tag,
            patterns=tuple(re.compile(pattern, flags=re.IGNORECASE) for pattern in patterns),
            context_patterns=tuple(
                re.compile(pattern, flags=re.IGNORECASE) for pattern in context_patterns
            ),
        )
        for tag, patterns, context_patterns in raw_rules
    ]


def topic_tags(headline: str, content: str, rules: list[TopicRule]) -> set[str]:
    text = f"{headline}\n{content}"
    return {
        rule.tag
        for rule in rules
        if any(pattern.search(text) for pattern in rule.patterns)
        and (
            not rule.context_patterns
            or any(pattern.search(text) for pattern in rule.context_patterns)
        )
    }
