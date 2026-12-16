# -*- coding: utf-8 -*-
"""第一阶段：局部抽取 + 全局校验（Local Extraction → Global Audit）。

架构变化
--------
旧版是"局部一路、全局一路，两路并行，各抽各的"。问题是两路都在抽规则，
抽出来的东西互相重复（实测 4109 条去重后只剩 1106 条），而且全局路抽的
规则没有局部路的页码溯源。

新版改成**串行流水线**：

1. 按章节树的大章节归组：一个小章节 = 局部块，一个大章节 = 全局审计块；
2. 先并行抽取所有小章节局部块，得到候选规则；
3. 再把该大章节的完整原文 + 其局部块候选规则一起交给模型，
   让它做一次**审计**：哪些规则漏了、哪些抽错了、哪些是重复的；
4. 合并审计结果，写入断点，再处理下一组。

为什么这样更好：全局环节不再"再抽一遍"，而是专门做**校验和补漏**，
所以它和局部环节是互补关系，不是竞争关系。重复率天然下降，
而且每条补充的规则都能落到具体块上。

另附两处质量修复（路线 C）：

* ``_infer_cor``：局部/全局文本没有 COR 等级，以前所有规则优先级都是默认 3，
  导致"优先级不同"这条冲突消解路径完全失效。现在按原文措辞推断一个等级
  （strong / reasonable / may），并标记为推断值，不冒充官方 COR。
* 局部 prompt 收紧：要求前件写全、没有明确决策的段落返回空列表，
  减少“有房颤就推荐抗凝”这种泛化规则。

命令行用法：

    python main.py extract --source deep        # 只跑本流程
    python main.py extract --source all         # 表格路 + 本流程
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # tqdm 是可选显示依赖；没装就退回文本进度
    tqdm = None

from . import 配置 as config
from .文本单元 import Unit, UnitGroup
from .表格抽取 import _as_rule_list, locate_quote, validate_rule
from .指南解析 import Recommendation
from .引文对齐 import best_window
from .模式定义 import Atom, Hyperedge

LOCAL_SYSTEM = (
    "You are a clinical guideline knowledge compiler. "
    "You read one page block of a guideline and extract its clinical rules. "
    "Reply with JSON only, no prose."
)

AUDIT_SYSTEM = (
    "You are a clinical guideline auditor. You verify rules extracted from page blocks "
    "against the full source text of those blocks. Reply with JSON only, no prose."
)

RULE_SCHEMA = """SCHEMA
{"rules":[
  {"kind":"treatment|diagnosis|risk_assessment|monitoring|dose|lifestyle|procedure|follow_up|other",
   "population":str,
   "tail":[{"var":str,"op":"eq|gte|lte|gt|lt|in|exists","value":any,"negated":bool,"quote":str}],
   "head":{"var":str,"op":"eq","value":any,"quote":str},
   "guard":{"priority":int,"temporality":"none|before|after|ongoing","exception":str},
   "risk_level":"high|moderate|low",
   "rationale":str}
]}

RULES
- tail must include EVERY condition the text states for that rule: population, age, sex,
  comorbidity, severity class, risk score, current medication, timing, contraindication.
  A rule with a single vague condition is almost always wrong.
- quote must be copied verbatim from the text. Never paraphrase or expand abbreviations.
- head is the single conclusion. For "should not" use value false.
- var is lowercase snake_case naming a clinical variable, not a sentence.
- If the text is background, mechanism, or figure caption with no clinical decision,
  return {"rules":[]}. An empty list is a valid and expected answer."""

LOCAL_PROMPT = """PAGE BLOCK {uid}  (guideline {guideline}, page {page})
CHAPTER: {chapter}
SECTION PATH: {section_path}
SECTION: {section}

TEXT
{text}

TASK
Extract the clinical rules stated in this block. A rule must have a clear decision
(recommended / not recommended / should / target / threshold). Descriptions of
epidemiology, pathophysiology or trial results are NOT rules — return [] for those.
Write every condition the text states into tail; do not drop qualifiers.
""" + RULE_SCHEMA

AUDIT_PROMPT = """GLOBAL AUDIT WINDOW {gid}  (guideline {guideline})
This window contains {block_count} consecutive page blocks, about {char_count} characters.

=== SOURCE TEXT ===
{text}

=== RULES ALREADY EXTRACTED FROM THESE BLOCKS ===
{rules}

TASK
Audit the extracted rules against the source text. Report only four things:

1. "missing": clinical rules clearly stated in the source text but absent from the list.
   Every missing rule must carry a verbatim quote from the source text.
2. "wrong": extracted rules whose head, tail or quote contradicts the source text.
   Give the rule id and a short reason.
3. "duplicates": groups of rule ids that express the SAME rule.
   The first id in each group is kept, the rest are dropped.
4. "incomplete": extracted rules whose head is correct but whose tail MISSES a
   condition that the source text states. This is different from "wrong": every
   condition already in the rule is true, the rule is just not complete yet.
   For each one give the rule id, the missing condition(s) as atoms, and the id of
   the block where the supporting sentence appears. The quote must be copied
   verbatim from that block. Do not report a condition that is already in the tail.

Be strict. Only report a rule as missing when the text states it explicitly.
Do not invent rules or conditions to look thorough. If everything is fine, return empty lists.

Reply exactly:
{{"missing":[{{"kind":"...","population":"...","tail":[{{"var":"...","op":"eq","value":true,"negated":false,"quote":"..."}}],"head":{{"var":"...","op":"eq","value":true,"quote":"..."}},"guard":{{"priority":3,"temporality":"none","exception":""}},"risk_level":"moderate","rationale":"..."}}],
 "wrong":[{{"id":"L-00001-0","reason":"..."}}],
 "duplicates":[["L-00001-0","L-00002-1"]],
 "incomplete":[{{"id":"L-00037-0","add":[{{"var":"egfr","op":"lt","value":30,"negated":false,"quote":"..."}}],"block":"L-00041"}}],
 "verdict":"pass|fail"}}
"""

# 按措辞推断推荐强度。这不是官方 COR，只用来给冲突消解提供优先级差异。
_STRONG_HARM = ("should not", "is not recommended", "contraindicated", "is harmful", "no benefit", "do not")
_STRONG_BENEFIT = ("is recommended", "are recommended", "should be", "is indicated", "is beneficial")
_MODERATE = ("is reasonable", "may be useful", "can be useful", "may be considered", "is reasonable to")
_WEAK = ("might be", "may be reasonable", "could be considered", "may be considered")


def _infer_cor(text: str) -> tuple[str, bool]:
    """根据措辞推断一个近似的推荐强度，返回 ``(cor, inferred)``。

    指南里两路文本没有表格那三列，所以这里只能从用词判断：
    ``should not`` 对应 3 类有害，``is recommended`` 对应 1 类，
    ``is reasonable`` 对应 2a，``might be`` 对应 2b。

    返回值里的 ``inferred=True`` 会写进 ``edge.meta``，
    提醒报告和论文：这是推断值，不是官方 COR。
    """
    t = (text or "").lower()
    if any(k in t for k in _STRONG_HARM):
        return "3:harm", True
    if any(k in t for k in _STRONG_BENEFIT):
        return "1", True
    if any(k in t for k in _MODERATE):
        return "2a", True
    if any(k in t for k in _WEAK):
        return "2b", True
    return "", False


def _unit_to_rec(unit: Unit) -> Recommendation:
    """把局部单元包装成 ``Recommendation``，复用现有规则校验函数。"""
    cor, inferred = _infer_cor(unit.text)
    return Recommendation(
        id=unit.uid,
        guideline=unit.guideline,
        guideline_short=unit.guideline_short,
        guideline_title=unit.guideline,
        document=str(unit.meta.get("document") or ""),
        source_file="",
        line=unit.page,
        table_index=-1,
        section=unit.section,
        table_title="",
        cor=cor,
        loe="",
        text=unit.text,
        text_raw=unit.text,
        support_text="",
    )


def _group_to_rec(group: UnitGroup) -> Recommendation:
    """把全局窗口包装成 ``Recommendation``，用于校验阶段补漏规则的引文定位。"""
    cor, _ = _infer_cor(group.text)
    return Recommendation(
        id=group.gid,
        guideline=group.guideline,
        guideline_short=group.guideline_short,
        guideline_title=group.guideline,
        document="",
        source_file="",
        line=-1,
        table_index=-1,
        section=group.section,
        table_title="",
        cor=cor,
        loe="",
        text=group.text,
        text_raw=group.text,
        support_text="",
    )


def _checkpoint_path(groups: list[UnitGroup], client, tag: str = "") -> Path:
    """按“组的编号列表 + 模型（+切分模式后缀）”生成断点路径。

    ``tag`` 只在树模式传 ``"_章节树"``：两种切法的组 id 本来就不一样，但多一个
    后缀可以让「换切法」这件事在文件系统上直接可见，避免误续跑。
    """
    parts = [client.model, str(len(groups))] + [g.gid for g in groups[:50]]
    if tag:
        # 只在树模式插进去：legacy 的摘要必须和昨天完全一致，否则昨天的断点会失效，
        # 一次跑了几十分钟的结果就得重来。
        parts.insert(1, tag)
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]
    return config.CHECKPOINT_DIR / f"deep_audit_{tag.lstrip('_')}{digest}.json"


def _load_checkpoint(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("done", {}) if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _write_checkpoint(path: Path, done: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"done": done}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _build_edges(unit: Unit, raws: list[dict]) -> list[Hyperedge]:
    """把模型给的规则整理成超边，并盖上来源标记。"""
    rec = _unit_to_rec(unit)
    inferred = rec.cor != ""
    out: list[Hyperedge] = []
    for k, raw in enumerate(raws):
        edge, _why = validate_rule(raw, rec, k)
        if edge is None:
            continue
        edge.origin = "local"
        edge.meta.update({
            "unit_id": unit.uid,
            "page": unit.page,
            "block_ids": unit.block_ids,
            "document": unit.meta.get("document", ""),
            "section_key": f"{unit.guideline}::{(unit.section or '').strip()}",
            "cor_inferred": inferred,
            # 树模式下才有；legacy 模式为空字符串，不影响任何现有计算。
            "chapter": unit.meta.get("chapter", ""),
            "section_path": unit.meta.get("section_path", []),
        })
        out.append(edge)
    return out


def _norm(s: str) -> str:
    """文本归一化：只保留字母数字。

    与 ``verify._norm`` 的口径一致（大小写、标点、空白都不影响比较）。
    这里单独实现是为了避免 ``深度抽取`` 反向依赖 ``verify``（verify 会拉起
    engine/graph，抽取阶段不需要这些）。
    """
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _page_of_block(group: UnitGroup, uid: str) -> int:
    """从一个窗口的文本里解析某个块标题上的页码。

    窗口文本由 ``=== BLOCK L-00041 [page 37] ===`` 这样的标记拼成，
    所以不需要额外索引，直接正则找即可。
    """
    if not uid:
        return -1
    m = re.search(rf"=== BLOCK {re.escape(uid)} \[page (\d+)\] ===", group.text)
    return int(m.group(1)) if m else -1


def _format_rules_for_audit(edges: list[Hyperedge]) -> str:
    """把候选规则列成紧凑清单，供审计模型逐条核对。"""
    if not edges:
        return "(no rules extracted)"
    lines: list[str] = []
    for e in edges:
        tail = ", ".join(a.text() for a in e.tail) or "(empty)"
        quote = (e.head.quote or "")[:100]
        lines.append(
            f"[{e.id}] IF {tail} THEN {e.head.text()}\n"
            f"    quote: \"{quote}\""
        )
    return "\n".join(lines)


def _call(client, system: str, prompt: str, max_tokens: int) -> object | None:
    """统一的模型调用，失败返回 None（不抛异常，交给上层记录）。"""
    try:
        return client.chat_json(system, prompt, max_tokens=max_tokens, retries=1)
    except Exception:  # noqa: BLE001
        return None


def _extract_one(unit: Unit, client, max_tokens: int) -> tuple[Unit, list[dict] | None]:
    """抽取单个局部单元。"""
    prompt = (
        LOCAL_PROMPT
        .replace("{uid}", unit.uid)
        .replace("{guideline}", unit.guideline_short)
        .replace("{page}", str(unit.page if unit.page >= 0 else "-"))
        # 树模式下这两个字段才有真值；legacy 模式下退化成 "-"，prompt 长度几乎不变。
        .replace("{chapter}", str(unit.meta.get("chapter") or "-")[:160])
        .replace(
            "{section_path}",
            " > ".join(unit.meta.get("section_path") or [])[:300] or "-",
        )
        .replace("{section}", (unit.section or "-")[:160])
        .replace("{text}", unit.text)
    )
    payload = _call(client, LOCAL_SYSTEM, prompt, max_tokens)
    if payload is None:
        return unit, None
    return unit, _as_rule_list(payload)


def _audit_group(group: UnitGroup, edges: list[Hyperedge], client) -> dict | None:
    """对一组局部单元的抽取结果做全局审计。"""
    prompt = (
        AUDIT_PROMPT
        .replace("{gid}", group.gid)
        .replace("{guideline}", group.guideline_short)
        .replace("{block_count}", str(group.meta.get("block_count", len(group.local_units))))
        .replace("{char_count}", str(group.meta.get("char_count", len(group.text))))
        .replace("{text}", group.text)
        .replace("{rules}", _format_rules_for_audit(edges))
    )
    payload = _call(client, AUDIT_SYSTEM, prompt, 6000)
    return payload if isinstance(payload, dict) else None


def _merge_audit(
    local_edges: list[Hyperedge], audit: dict, group: UnitGroup
) -> tuple[list[Hyperedge], dict]:
    """按审计结论删除错误/重复规则，并补上遗漏的规则。

    返回 ``(合并后的规则, 审计统计)``。
    """
    stats = {
        "wrong_dropped": 0,
        "duplicates_dropped": 0,
        "missing_added": 0,
        "missing_rejected": 0,
        "missing_引文对齐ed": 0,
        "incomplete_added": 0,
        "incomplete_rejected": 0,
        "incomplete_skipped_existing": 0,
    }

    # 1) 删掉被判定为错误的规则
    wrong_ids = {
        str(x.get("id"))
        for x in (audit.get("wrong") or [])
        if isinstance(x, dict) and x.get("id")
    }
    kept = [e for e in local_edges if e.id not in wrong_ids]
    stats["wrong_dropped"] = len(local_edges) - len(kept)

    # 2) 按重复组去重，保留每组第一个
    drop: set[str] = set()
    for group_ids in (audit.get("duplicates") or []):
        if not isinstance(group_ids, list) or len(group_ids) < 2:
            continue
        for rid in group_ids[1:]:
            drop.add(str(rid))
    before = len(kept)
    kept = [e for e in kept if e.id not in drop]
    stats["duplicates_dropped"] = before - len(kept)

    # 3) 补上审计认为遗漏的规则
    rec = _group_to_rec(group)
    added: list[Hyperedge] = []

    # 模型经常不填 missing[].block。用引文反查一次窗口内的具体块，
    # 免得 156 条补漏规则全部带着空的 source_block / source_page。
    block_by_text = {str(u.uid): u for u in group.local_units}

    def infer_block(quote: str, hint: str) -> str:
        if hint and hint in block_by_text:
            return hint
        q = _norm(quote)
        if not q:
            return hint
        for uid, u in block_by_text.items():
            if q in _norm(u.text):
                return uid
        return hint

    for k, raw in enumerate(audit.get("missing") or []):
        if not isinstance(raw, dict):
            continue
        # 用一个明显不同的下标区间，避免和局部规则的编号撞车
        edge, _why = validate_rule(raw, rec, 900 + k)
        if edge is None:
            stats["missing_rejected"] += 1
            continue
        # 补漏规则的结论引文必须是窗口原文里真实存在的片段。
        # validate_rule 的模糊匹配会放过「看起来像但不对应任何句子」的幻觉引文，
        # 而这类规则一旦入图，I1 就会把它们算成永久违规。
        # 先用精确/模糊定位修一下措辞差异；实在找不到就整条拒绝。
        head_quote = edge.head.quote or ""
        if head_quote:
            start, end = locate_quote(head_quote, rec.text)
            if start >= 0:
                edge.head.quote_start, edge.head.quote_end = start, end
            else:
                window = best_window(rec.text, head_quote)
                if window is None:
                    stats["missing_rejected"] += 1
                    continue
                start, end = window
                edge.head.meta = dict(edge.head.meta or {})
                edge.head.meta["引文对齐ed_from"] = head_quote
                edge.head.quote = rec.text[start:end]
                edge.head.quote_start, edge.head.quote_end = start, end
                stats["missing_引文对齐ed"] += 1
        edge.origin = "global_audit"
        block = infer_block(
            str(edge.head.quote or ""), str(raw.get("block") or ""),
        )
        edge.meta.update({
            "group_id": group.gid,
            "from_audit": True,
            "section_key": f"{group.guideline}::{(group.section or '').strip()}",
            # 补出来的规则也要能溯源到「哪一块、第几页」，否则它们的引文无从回查。
            "chapter": group.meta.get("chapter", ""),
            "source_block": block,
            "source_page": _page_of_block(group, block),
        })
        added.append(edge)

    stats["missing_added"] = len(added)

    # 4) 给已有规则补前件（incomplete）
    #    这是本阶段最值钱的一条：临床规则最常见的错误不是「写错」，而是「漏条件」。
    #    每个条件都真实存在，只是不全，所以永远不会被判成 wrong。
    by_id = {e.id: e for e in kept}
    for raw in (audit.get("incomplete") or []):
        if not isinstance(raw, dict):
            continue
        edge = by_id.get(str(raw.get("id") or ""))
        if edge is None:
            stats["incomplete_rejected"] += 1
            continue
        block = str(raw.get("block") or "")
        page = _page_of_block(group, block)

        added_atoms = 0
        for atom_raw in (raw.get("add") or []):
            if not isinstance(atom_raw, dict):
                continue
            atom = Atom.from_dict(atom_raw)
            # 硬闸门：引文必须能在**这条规则自己的原文**里找到。
            # 之前这里用的是 group.text（整个审计窗口），而 verify 是按 e.text
            # 校验偏移的，于是补出来的原子全部带着错误的 quote_start/quote_end，
            # 在 I1 里变成假违规。引文若只出现在同窗口的另一块里，宁可不补。
            if not atom.quote or _norm(atom.quote) not in _norm(edge.text or ""):
                continue
            # 同一个变量已经有了：不再追加。宁可漏补，也不要造出自相矛盾的前件
            # （例如原有的 age>=65 和新补的 age>=75 会同时出现在 tail 里）。
            if any(a.var == atom.var for a in edge.tail):
                stats["incomplete_skipped_existing"] += 1
                continue
            start, end = locate_quote(atom.quote, edge.text or "")
            if start >= 0:
                atom.quote_start, atom.quote_end = start, end
            atom.meta = dict(atom.meta or {})
            atom.meta["completed_by"] = "audit"
            atom.meta["completed_from_block"] = block
            edge.tail.append(atom)
            added_atoms += 1

        if added_atoms:
            edge.meta["completed_by"] = "audit"
            edge.meta["completed_from_block"] = block
            edge.meta["completed_page"] = page
            stats["incomplete_added"] += added_atoms
        else:
            stats["incomplete_rejected"] += 1

    return kept + added, stats


def extract_with_audit(
    local_units: list[Unit],
    client,
    *,
    group_size: int = 8,
    limit: int | None = None,
    quiet: bool = False,
    resume: bool = True,
    workers: int = 4,
) -> tuple[list[Hyperedge], dict]:
    """主流程：章节树小章节局部抽取 → 大章节全局审计。

    局部块按大章节归组；局部抽取全局并行，随后按大章节并行做全局审计。
    """
    from . import 文本单元

    groups = 文本单元.build_groups(local_units, group_size)
    if limit:
        groups = groups[:limit]

    tag = "_章节树" if getattr(config, "CHUNK_MODE", "legacy") == "章节树" else ""
    checkpoint = _checkpoint_path(groups, client, tag)
    done = _load_checkpoint(checkpoint) if resume else {}

    edges: list[Hyperedge] = []
    errors: list[str] = []
    audit_stats = {
        "groups": 0,
        "wrong_dropped": 0,
        "duplicates_dropped": 0,
        "missing_added": 0,
        "missing_rejected": 0,
        "missing_引文对齐ed": 0,
        "incomplete_added": 0,
        "incomplete_rejected": 0,
        "incomplete_skipped_existing": 0,
        "audit_failed": 0,
    }

    todo: list[UnitGroup] = []
    resumed = 0
    for g in groups:
        rec = done.get(g.gid)
        if rec and rec.get("ok"):
            for d in rec.get("edges", []):
                edges.append(Hyperedge.from_dict(d))
            for k, v in (rec.get("audit") or {}).items():
                if k in audit_stats:
                    audit_stats[k] += int(v or 0)
            resumed += 1
        else:
            todo.append(g)

    if resumed and not quiet:
        print(f"  [audit] 已完成 {resumed}/{len(groups)} 组，续跑 {len(todo)} 组", flush=True)
    if not quiet and tqdm is None and todo:
        print("  [audit] 没检测到 tqdm，改用文本进度（每 5 组刷新一次）", flush=True)

    bar = None

    started = time.time()
    finished = 0
    per_group = max(1, int(workers))

    try:
        # 第一步：全局并行抽取所有局部块（不再按组串行）
        local_by_gid: dict[str, list[Hyperedge]] = {g.gid: [] for g in todo}
        failed_gids: set[str] = set()
        total_units = sum(len(g.local_units) for g in todo)
        local_bar = None
        if not quiet and tqdm is not None and total_units:
            local_bar = tqdm(total=total_units, desc="local-extract", unit="unit", dynamic_ncols=True)
        try:
            with ThreadPoolExecutor(max_workers=max(4, int(workers))) as pool:
                fut_map = {
                    pool.submit(_extract_one, u, client, 4000): (g.gid, u)
                    for g in todo for u in g.local_units
                }
                for fut in as_completed(fut_map):
                    gid, unit = fut_map[fut]
                    _, raws = fut.result()
                    if local_bar is not None:
                        local_bar.update(1)
                        local_bar.set_postfix(ok=len(local_by_gid[gid]), refresh=False)
                    if raws is None:
                        errors.append(f"{unit.uid}: llm_failed")
                        failed_gids.add(gid)
                        continue
                    local_by_gid[gid].extend(_build_edges(unit, raws))
        finally:
            if local_bar is not None:
                local_bar.close()

        # 第二步：全局并行做每个 8 块组的全局审计
        def _audit_one(group):
            local_edges = local_by_gid.get(group.gid, [])
            audit = _audit_group(group, local_edges, client)
            if audit is None:
                return group, local_edges, None, {}
            merged, mstats = _merge_audit(local_edges, audit, group)
            return group, merged, audit, mstats

        if not quiet and tqdm is not None and todo:
            bar = tqdm(total=len(todo), desc="global-audit", unit="group", dynamic_ncols=True)
        with ThreadPoolExecutor(max_workers=max(4, int(workers))) as pool:
            futs = [pool.submit(_audit_one, g) for g in todo]
            for fut in as_completed(futs):
                group, merged, audit, mstats = fut.result()
                if audit is None:
                    audit_stats["audit_failed"] += 1
                else:
                    for k, v in mstats.items():
                        audit_stats[k] = audit_stats.get(k, 0) + v
                edges.extend(merged)
                audit_stats["groups"] += 1
                if group.gid not in failed_gids:
                    done[group.gid] = {
                        "ok": True,
                        "edges": [e.to_dict() for e in merged],
                        "audit": mstats,
                    }
                    _write_checkpoint(checkpoint, done)
                finished += 1
                if bar is not None:
                    bar.update(1)
                    bar.set_postfix(rules=len(edges), refresh=False)
                elif not quiet and (finished % 5 == 0 or finished == len(todo)):
                    elapsed = time.time() - started
                    rate = finished / elapsed if elapsed else 0
                    eta = (len(todo) - finished) / rate if rate else 0
                    print(
                        f"  [audit] {finished}/{len(todo)} 组 | {len(edges)} 条规则 | "
                        f"{elapsed:.0f}s 已用 | 约 {eta:.0f}s 剩余",
                        flush=True,
                    )
    finally:
        if bar is not None:
            bar.close()

    stats = {
        "groups": len(groups),
        "resumed": resumed,
        "processed": len(todo),
        "edges": len(edges),
        "errors": errors[:50],
        "error_count": len(errors),
        "audit": audit_stats,
        "seconds": round(time.time() - started, 1),
        "checkpoint": config.display_path(checkpoint),
    }
    return edges, stats


def save(edges: list[Hyperedge], stats: dict, path: Path | None = None) -> Path:
    """把结果落盘。写之前按 ID 去重，保证 Neo4j 不会因撞 ID 丢节点。"""
    path = path or config.DEEP_HYPEREDGES_JSON

    seen: set[str] = set()
    unique: list[Hyperedge] = []
    for e in edges:
        if e.id in seen:
            continue
        seen.add(e.id)
        unique.append(e)

    payload = {
        "stats": stats,
        "hyperedge_count": len(unique),
        "hyperedges": [e.to_dict() for e in unique],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load(path: Path | None = None) -> tuple[list[Hyperedge], dict]:
    """读取结果。"""
    path = path or config.DEEP_HYPEREDGES_JSON
    data = json.loads(path.read_text(encoding="utf-8"))
    edges = [Hyperedge.from_dict(d) for d in data.get("hyperedges", [])]
    return edges, data.get("stats", {})
