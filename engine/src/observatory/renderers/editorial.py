from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..config import InstanceConfig


def format_item_badge(
    kind: str,
    endorsement_raw: str | None,
    features_raw: str | None = None,
) -> str:
    """Build a compact endorsement badge matching treesnap conventions."""
    parts = [kind or "paper"]
    try:
        end = json.loads(endorsement_raw or "{}")
    except ValueError:
        end = {}
    if not isinstance(end, dict):
        end = {}
    try:
        feat = json.loads(features_raw or "{}") if features_raw else {}
    except ValueError:
        feat = {}
    if not isinstance(feat, dict):
        feat = {}

    in_cites = int(feat.get("in_cites") or 0)
    cited_by = int(feat.get("cited_by_count") or end.get("cited_by_count") or 0)
    lw_s = feat.get("lw_score") if "lw_score" in feat else end.get("lw_score")
    lw_c = feat.get("lw_comments") if "lw_comments" in feat else end.get("lw_comments")
    has_code = bool(feat.get("has_code") or end.get("code_urls"))
    cites_lm = int(feat.get("cites_landmark") or 0)
    venue = str(feat.get("venue") or end.get("venue") or "").strip()
    has_pr = bool(feat.get("has_peer_review"))

    if in_cites > 0:
        parts.append(f"in:{in_cites}")
    if cited_by > 0:
        parts.append(f"cite:{cited_by}")
    if lw_s is not None or lw_c is not None:
        parts.append(f"lw:{int(lw_s or 0)}/{int(lw_c or 0)}c")
    if has_code:
        parts.append("code")
    if cites_lm > 0:
        parts.append(f"lm:{cites_lm}")
    if has_pr and venue:
        parts.append(venue[:24])
    return "|".join(parts)


def safe_item_filename(item_id: str) -> str:
    """Convert an item_id (e.g. openalex:W123) into a flat, safe Markdown filename."""
    cleaned = re.sub(r"[:/\s]+", "__", item_id.strip())
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned).strip("_")
    return f"{cleaned or 'item'}.md"


def notes_dir(instance: InstanceConfig) -> Path:
    return instance.root / "notes"


def note_path_for(instance: InstanceConfig, item_id: str) -> Path:
    return notes_dir(instance) / safe_item_filename(item_id)


def existing_note_ids(instance: InstanceConfig) -> set[str]:
    """Return item_ids that already have a saved deep-reading card in notes/."""
    ndir = notes_dir(instance)
    if not ndir.is_dir():
        return set()
    found: set[str] = set()
    for path in ndir.glob("*.md"):
        stem = path.stem
        if "__" in stem:
            found.add(stem.replace("__", ":", 1))
        try:
            head = path.read_text(encoding="utf-8", errors="replace")[:600]
        except OSError:
            continue
        m = re.search(r"^item_id:\s*['\"]?([^\n'\"]+)['\"]?\s*$", head, re.MULTILINE)
        if m:
            found.add(m.group(1).strip())
    return found


def _fmt_item_header(
    item: dict[str, Any],
    *,
    bucket: str = "",
    noted_ids: set[str] | None = None,
) -> str:
    iid = str(item["item_id"])
    date = str(item.get("event_ts") or "")[:10] or "—"
    badge = str(item.get("badge") or item.get("kind") or "paper")
    noted_flag = " [已精读]" if (noted_ids and iid in noted_ids) else ""
    bucket_flag = f" [{bucket}]" if bucket else ""
    return f"### `{iid}` | {date} | `{badge}`{bucket_flag}{noted_flag}\n**{item['headline']}**"


def render_scan_pack(
    *,
    domain_id: str,
    snapshot_at: str,
    cluster_ids: list[str],
    taste_text: str,
    in_branch: list[dict[str, Any]],
    citation_neighbors: list[dict[str, Any]],
    semantic_salvage: list[dict[str, Any]],
    noted_ids: set[str] | None = None,
) -> str:
    """Render a 2A wide-recall screening pack (titles + full abstracts) for Neon."""
    noted_ids = noted_ids or set()
    total = len(in_branch) + len(citation_neighbors) + len(semantic_salvage)
    clusters_str = ", ".join(cluster_ids)
    taste_block = taste_text.strip() or "（暂未配置 taste.md：优先挑选有清晰机制假说、跨组汇流或正面反例的工作。）"

    lines: list[str] = [
        f"# Observatory 2A 宽进扫街包 · `{domain_id}`",
        "",
        f"- **Snapshot**: `{snapshot_at}`",
        f"- **Target clusters**: `{clusters_str}`",
        f"- **Total items**: {total}（支条内 {len(in_branch)} / 1-hop 引文邻域 {len(citation_neighbors)} / 跨树语义打捞 {len(semantic_salvage)}）",
        "",
        "---",
        "",
        "## 给 Neon 的 2A 筛选指令（直接整份丢给 Gemini App）",
        "",
        "请通读下方全部条目（标题 + 完整摘要 + 背书徽章），执行**高召回宽进筛选（宁可多留、绝不漏掉潜在好论文）**：",
        "1. **硬丢弃**：如果标题和摘要连“具体做了什么实验/提了什么机制”都讲不清楚、或纯属与大模型内部机制无关的应用/合规报告，直接丢掉。",
        "2. **跨界与汇流优先**：尤其留意不同来源（如 `citation-neighbor`、`semantic-salvage`）与主支条在同一个机制问题上打架、互相印证或形成理论汇流的文章。",
        "3. **结合下方主编品味卡加亮排序（绝不因为不合口味就硬删客观重要的硬骨头）**：",
        "",
        "```markdown",
        taste_block,
        "```",
        "",
        "**你的输出格式要求**：",
        "- 挑出 **15–25 篇** 值得进 2B 验货池的 `item_id`，每篇给 1 句话说明入选理由（标注是“贴合品味 / 关键反例 / 跨界汇流 / 标杆对照”）。",
        "- 从中额外圈出 **2–3 篇「硬骨头探索位」**（客观分量重、评论多或卡在主线死穴上，但可能黑话密或不在常规偏好的论文），每篇用 2–3 句大白话翻译它到底在解决什么问题。",
        "- 最后单独给一行纯空格分隔的 `item_id` 列表，方便直接复制运行：`observatory inspect instances/papers interp <item_ids...>`",
        "",
        "---",
        "",
    ]

    sections = [
        ("一、支条内全量论文（In-Branch）", "in-branch", in_branch),
        ("二、1-hop 引文邻域（Citation Neighbors）", "citation-neighbor", citation_neighbors),
        ("三、跨树语义打捞（SPECTER2 Semantic Salvage）", "semantic-salvage", semantic_salvage),
    ]
    for title, bucket_tag, items in sections:
        lines.append(f"## {title} ({len(items)})")
        lines.append("")
        if not items:
            lines.append("（无）")
            lines.append("")
            continue
        for item in items:
            lines.append(_fmt_item_header(item, bucket=bucket_tag, noted_ids=noted_ids))
            url = str(item.get("canonical_url") or "").strip()
            if url:
                lines.append(f"- Link: {url}")
            tldr = str(item.get("tldr") or "").strip()
            if tldr:
                lines.append(f"- **S2 TL;DR**: {tldr}")
            abstract = str(item.get("content") or "").strip() or "（无摘要）"
            lines.append(f"- **Abstract**: {abstract}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_inspect_pack(
    *,
    domain_id: str,
    snapshot_at: str,
    taste_text: str,
    items: list[dict[str, Any]],
    citations: dict[str, dict[str, list[str]]],
    external_critiques: dict[str, dict[str, Any]],
    noted_ids: set[str] | None = None,
) -> str:
    """Render a 2B precision triage pack with abstracts, citation links, and external critiques."""
    noted_ids = noted_ids or set()
    taste_block = taste_text.strip() or "（暂未配置 taste.md）"

    lines: list[str] = [
        f"# Observatory 2B 验货包 · `{domain_id}`",
        "",
        f"- **Snapshot**: `{snapshot_at}`",
        f"- **Candidates**: {len(items)} 篇",
        "",
        "---",
        "",
        "## 给 Neon 的 2B 验货指令（直接整份丢给 Gemini App）",
        "",
        "请结合每篇的**完整摘要 + 池内引文关系 + 外部质疑（LessWrong 高赞评论 / OpenReview Weaknesses）**，帮主编拍板挑出 **5–8 篇**进全文精读：",
        "1. **主推位（4–6 篇）**：紧扣下方品味卡，优先挑能构成「正反交锋」「多组独立汇流」或「一针见血反例」的组合（注意标明是否已 `[已精读]`，已精读的可直接复用）。",
        "2. **硬骨头探索位（2–3 篇）**：即使黑话密集或偏离惯常偏好，只要在引用链/外部争议中绕不开，就留下来，并用 **2–3 句大白话**剥掉术语外壳，讲清它到底在干嘛、为什么值。",
        "3. **可跳过（Skip）**：用一句话点出硬伤（如结论超载、纯应用无机制推进、或审稿意见直接指出致命漏洞）。",
        "",
        "```markdown",
        taste_block,
        "```",
        "",
        "- 最后输出一行待精读 `item_id` 列表，方便直接复制运行：`observatory pack-read instances/papers interp <item_ids...>`",
        "",
        "---",
        "",
        "## 候选验货清单",
        "",
    ]

    for item in items:
        iid = str(item["item_id"])
        lines.append(_fmt_item_header(item, noted_ids=noted_ids))
        url = str(item.get("canonical_url") or "").strip()
        if url:
            lines.append(f"- **Link**: {url}")
        tldr = str(item.get("tldr") or "").strip()
        if tldr:
            lines.append(f"- **S2 TL;DR**: {tldr}")
        abstract = str(item.get("content") or "").strip() or "（无摘要）"
        lines.append(f"- **Abstract**: {abstract}")

        cinfo = citations.get(iid) or {}
        cites = cinfo.get("cites") or []
        cited_by = cinfo.get("cited_by") or []
        if cites:
            lines.append(f"- **Cites (in-pool/landmark)**: {'; '.join(cites)}")
        if cited_by:
            lines.append(f"- **Cited by (in-pool)**: {'; '.join(cited_by)}")

        crit = external_critiques.get(iid) or {}
        lw_comments = crit.get("lw_comments") or []
        or_reviews = crit.get("openreview") or []
        if lw_comments:
            lines.append("- **LessWrong Top Comments**:")
            for cm in lw_comments:
                lines.append(
                    f"  - `[score:{cm.get('score', 0)} | {cm.get('author', 'anon')} | {cm.get('posted_at', '')}]` "
                    f"{cm.get('text', '').strip()}"
                )
        if or_reviews:
            lines.append("- **OpenReview Reviews / Weaknesses**:")
            for idx, rv in enumerate(or_reviews, 1):
                meta_bits = [b for b in (f"rating={rv['rating']}" if rv.get("rating") else "", f"soundness={rv['soundness']}" if rv.get("soundness") else "") if b]
                header = f"Review #{idx}" + (f" ({', '.join(meta_bits)})" if meta_bits else "")
                lines.append(f"  - **{header}**:")
                if rv.get("weaknesses"):
                    lines.append(f"    - Weaknesses: {rv['weaknesses'].strip()}")
                if rv.get("limitations"):
                    lines.append(f"    - Limitations: {rv['limitations'].strip()}")
        if not lw_comments and not or_reviews:
            lines.append("- **External Critiques**: （无公开 LW 评论 / 未命中 OpenReview 记录）")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_read_card_prompt(
    item: dict[str, Any],
    fulltext_payload: dict[str, Any],
) -> str:
    """Render a standalone Hydrogen/Gemini prompt + cleaned fulltext for generating notes/<id>.md."""
    iid = str(item["item_id"])
    title = str(item["headline"])
    url = str(fulltext_payload.get("url") or item.get("canonical_url") or "")
    source_kind = str(fulltext_payload.get("source") or "abstract_only")
    evidence_level = "full-text-checked" if fulltext_payload.get("status") == "ok" else "abstract-only"
    note = str(fulltext_payload.get("note") or "").strip()
    body = str(fulltext_payload.get("text") or item.get("content") or "").strip()
    comments = fulltext_payload.get("comments") or []

    safe_name = safe_item_filename(iid)
    lines: list[str] = [
        f"# 精读底卡提取任务 · `{iid}`",
        "",
        f"> 请把下面输出保存为：`instances/papers/notes/{safe_name}`",
        f"> 文本来源：`{source_kind}` | 证据级别：`{evidence_level}`",
    ]
    if note:
        lines.append(f"> 备注：{note}")
    lines.extend(
        [
            "",
            "---",
            "",
            "## 给 Hydrogen 的指令",
            "",
            "请通读下方提供的论文/博文全文，严格按以下 **YAML Frontmatter + 4 个硬槽位** 输出结构化精读解剖卡（中文输出，关键术语保留英文原文）。",
            "**硬性纪律**：",
            "- 严禁顺着作者摘要的公关叙事拔高结论；只写文本里**实打实测过并证明**了的东西。",
            "- 如果原文只测了小模型 / 合成任务 / 相关性观察，必须在“证据半径与硬事实”里写死，并在“禁止推导”里点破不能乱推成什么通用结论。",
            "- 如果文中没有某项信息，直接写“未披露 / 未测试”，绝不脑补。",
            "",
            "请直接输出下面格式的完整 Markdown：",
            "",
            "```markdown",
            "---",
            f"item_id: {iid}",
            f'title: "{title.replace(chr(34), chr(39))}"',
            f"url: {url}",
            f"evidence_level: {evidence_level}",
            'one_line_claim: "<一句话客观概括作者实际做成了什么，不带形容词>"',
            "---",
            "",
            "## 1. 它在跟谁较劲",
            "- 针对的核心问题 / 想推翻或修补哪个前置假设：",
            "- 站在哪些具体工作肩膀上 / 跟谁正面打架：",
            "",
            "## 2. 去黑话机制",
            "- （剥掉公式和包装黑话，用 3–5 句大白话讲清它底层到底怎么运作）",
            "",
            "## 3. 证据半径与硬事实",
            "- **模型与规模**：",
            "- **数据、任务与对照组**：",
            "- **验证性质**：相关性观察 / 因果干预（具体手段） / 理论推导",
            "- **核心定量结果**：",
            "- **禁止推导（Prohibited Inference）**：从这组实验里**不能**推导出什么结论？",
            "",
            "## 4. 裂痕、外部刀子与关键摘录",
            "- **未排除的混杂因素与方法漏洞**：",
            "- **外部质疑（LW 评论 / 审稿意见 / 作者自述局限）**：",
            "- **关键原话或数据摘录（1–2 处，带章节定位）**：",
            "```",
            "",
            "---",
            "",
            f"## 原文材料：{title}",
            "",
            f"- Item ID: `{iid}`",
            f"- URL: {url}",
            "",
            body,
            "",
        ]
    )

    if comments:
        lines.extend(["---", "", "## 附：LessWrong 高赞评论", ""])
        for cm in comments:
            lines.append(
                f"### `{cm.get('author', 'anon')}` (score={cm.get('score', 0)}, {cm.get('posted_at', '')})"
            )
            lines.append(str(cm.get("text") or "").strip())
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"
