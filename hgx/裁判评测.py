# -*- coding: utf-8 -*-
"""可比指标 + LLM 裁判评测层（只读，不改图）。

为什么需要这一层
----------------
四条不变量（I1-I4）原本的分母是「被测系统自己的产出」：VDH 在 461 条自己判定的
高风险规则上算出口覆盖率，CPGPrompt 在它自己的节点上算，两个 100% 不是同一批
对象，不能相减；NLP 审计前后图的规模也变了，两个「率」相减同样没有意义。

这一层把分母换成**外部固定锚清单**（``data/eval_anchors.json``，从
``data/recommendations.json`` 抽样得到，与任何系统无关），于是四个配置

    vhd_nopost / vhd_det / vhd_nlppost（可选加 cpgprompt / nice2asp）

在同一批题上被同一个裁判打分，对照实验与消融实验才真正可比。

四个指标（名字沿用论文，只换测量协议）
--------------------------------------
* M1 证据忠实度（原 evidence closure / I1）：断言 vs 原文，六档分类。
* M2 条件接地率（原 grounding necessity / I2 的泛化）：每个条件四档分类。
* M3 冲突覆盖与消解（原 conflict coverage / I3）：每条预注册冲突四档分类。
* M4 安全出口完备率（原 safe-exit completeness / I4）：每条高风险推荐四档分类。

裁判只做**局部判定**：一条断言 vs 一段原文、一个条件 vs 一段原文。不做整图
1-10 分打分——那是不可复现的。

命令
----
    python main.py judge-eval anchors      # 生成固定锚清单（不调模型）
    python main.py judge-eval plan         # 只做映射，不调模型，先看覆盖率
    python main.py judge-eval verify       # 用裁判核验冲突锚（一次，结果冻结）
    python main.py judge-eval run          # 正式评测（有缓存，可断点续跑）
    python main.py judge-eval check --n 30 # 顺序敏感性抽查（反向选项重判）
    python main.py judge-eval report       # 用已有 JSON 重画 Markdown
    python main.py judge-eval run --no-cache # 不缓存，重新跑

"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import requests

from . import 配置 as config
from .本地模型 import DiskCache, sha

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
PROMPT_VERSION = "je5"

DEFAULT_CPG = Path(r"D:\CPGPrompt")
DEFAULT_NICE = Path(r"D:\NICE2ASP")

PROP_LIMIT = 120
CONFLICT_LIMIT = 40
EXIT_LIMIT = 60

# 锚清单规模用档位表示，命令行只记一个 --size 就够了。
# 每档是 (命题锚条数, 冲突候选条数, 高风险出口锚条数)。
SIZE_PRESETS = {
    "tiny":   (20, 10, 20),    # 跑通链路，几十秒
    "small":  (120, 40, 60),   # 旧版默认，几分钟
    "medium": (300, 100, 120), # 现在论文用的规模
    "large":  (500, 150, 180), # 想更稳时用
    "full":   (660, 240, 192), # 用尽全部推荐池
}
DEFAULT_SIZE = "medium"
# 默认评的任务：m1t=I1 可追溯性，m2x=I2 跨读许可，m3=冲突，m4=出口
DEFAULT_TASKS = ("m1t", "m2x", "m3", "m4")

SYSTEM_KEYS = [
    "agent_base", "agent", "cpgprompt", "nice2asp", "graphrag", "lightrag",
    "hypergraphrag",
]
SYSTEM_NAMES = {
    "agent_base": "VDH Agent (章节树基线，未优化)",
    "agent": "VDH Agent (NLP Agent 优化)",
    "cpgprompt": "CPGPrompt",
    "nice2asp": "NICE2ASP",
    "graphrag": "GraphRAG",
    "lightrag": "LightRAG",
    "hypergraphrag": "HyperGraphRAG",
}
# 七个系统：VDH 两个消融 + CPGPrompt + NICE2ASP + GraphRAG + LightRAG + HyperGraphRAG
DEFAULT_SYSTEMS = ("agent_base", "agent", "cpgprompt", "nice2asp",
                   "graphrag", "lightrag", "hypergraphrag")

# CPGPrompt 没有推荐编号，只能靠文本相似度映射；阈值可在命令行覆盖。
CPG_MIN_SCORE = 0.22

# 高风险动作：只用这一份词表，保证锚清单不依赖任何系统的风险判定。
HIGH_RISK_RE = re.compile(
    r"\b(ablation|surg\w*|implant\w*|device|anticoagul\w*|thrombolys\w*|"
    r"pci|stent\w*|bypass|transplant\w*|cardioversion|dialysis|biopsy|contrast)\b",
    re.I,
)
# 原文里出现过的「出口类」措辞：只用于给 M4 的高风险锚分层，避免整批锚都没有出口。
EXIT_LIKE_RE = re.compile(
    r"(hold|reduc\w*|discontinu\w*|stop|withhold|refer\w*|admit|reassess|re-evaluat\w*|"
    r"monitor\w*|consult\w*)",
    re.I,
)
NEGATIVE_RE = re.compile(
    r"(not recommended|should not|do not|is not recommended|contraindicat\w*|"
    r"avoid|no benefit|should be avoided|not be used|harm)",
    re.I,
)
# 更严格的「禁止性」模式：只认明确否定动作的句子，避免把
# "if other agents are not tolerated" 这类条件从句当成否定推荐。
PROHIBIT_RE = re.compile(
    r"(is not recommended|are not recommended|should not be|should be avoided|"
    r"must not|avoid (the )?combination|not be used|is contraindicated|are contraindicated|"
    r"do not recommend|no benefit)",
    re.I,
)
_COR_LOE_RE = re.compile(r"\(COR\s*([^,)]+),\s*LOE\s*([^)]+)\)")
_ASP_REC_RE = re.compile(r"%\s*\[([A-Z]{2,4}-R\d+)\]")

STOPWORDS = {
    "the", "a", "an", "of", "in", "for", "with", "and", "or", "to", "is", "are",
    "be", "as", "at", "by", "on", "that", "this", "these", "those", "it", "its",
    "patients", "patient", "should", "may", "can", "recommended", "recommend",
    "use", "used", "using", "there", "their", "has", "have", "had", "if", "when",
    "who", "which", "than", "more", "less", "not", "no", "do", "does", "been",
    "was", "were", "will", "would", "also", "any", "all", "other", "into",
}

# --------------------------------------------------------------------------- #
# 判定选项：固定措辞 + 固定代码，方便跨轮、跨系统比较
# --------------------------------------------------------------------------- #
M1_OPTIONS = [
    ("C1", "quoted_supported",
     "The atom carries a quote; the quote is verbatim in the passage AND supports the atom."),
    ("C2", "quoted_unsupported",
     "The atom carries a quote that is in the passage, but does not support the atom."),
    ("C3", "no_quote",
     "The atom carries no quote at all, so it cannot be traced back to the passage."),
    ("C4", "quote_not_found",
     "The claimed quote does not appear verbatim in the passage."),
]

M1T_OPTIONS = [
    ("T1", "declared_supported",
     "表示中明确可见出处定位（quote、推荐编号、section_path、provenance 字段、章节切分 id 等），"
     "且声明内容被原文支持。"),
    ("T2", "recoverable_only",
     "没有显式 locator，但声明内容能被原文支持、可通过检索恢复。"),
    ("T3", "unsupported", "声明内容不被原文支持。"),
    ("T4", "no_representation", "系统没有给出该推荐的表示。"),
]

M2X_OPTIONS = [
    ("L1", "no_cross_read",
     "没有复用其他小节/章节的概念（0 暴露）。"),
    ("L2", "licensed_cross_read",
     "复用了其他小节概念，且有 license/provenance 桥接字段或原文明确允许。"),
    ("L3", "unlicensed_cross_read",
     "复用了其他小节概念但没有任何许可依据。"),
    ("LU", "unclear", "无法从表示与原文判断。"),
]

M2_OPTIONS = [
    ("G1", "explicitly_required",
     "原文明确把该条件（或数值阈值）列为该推荐的必需条件。"),
    ("G2", "merely_mentioned",
     "原文提到该主题，但没有把它作为该推荐的条件。"),
    ("G3", "not_supported",
     "原文不支持把该条件加到该推荐上。"),
    ("G4", "cross_domain_unlicensed",
     "条件只来自其他指南/章节，且表示中没有标注来源。"),
]

M3_OPTIONS = [
    ("C1", "not_both_represented",
     "系统没有同时表示两条推荐，冲突不可见。"),
    ("C2", "both_resolved_correctly",
     "两侧都表示，且系统给出了显式消解：RESOLVER 字段、RESOLVER EVIDENCE、guard.priority、"
     "人群分流、时序/剂量区分，或正文中明确的优先级/适用条件分离；且该消解与原文一致。"),
    ("C3", "both_unresolved",
     "两侧都表示但没有任何消解：没有 RESOLVER/priority/population/temporality 字段，"
     "也没有明确分离表述，看起来可同时适用。"),
    ("C4", "both_resolved_incorrectly",
     "两侧都表示且给出了消解，但消解与原文矛盾（例如把真冲突判为兼容）。"),
]

M4_OPTIONS = [
    ("E1", "verified_exit",
     "存在可执行出口动作（hold/reduce/stop/refer/admit/reassess，或 EXIT 字段中的 action），"
     "且 evidence 能在当前 PASSAGE 或 EXIT SOURCE PASSAGE 中逐字找到依据。"),
    ("E2", "monitoring_only",
     "只有监测/随访/复查，没有减量、停药、转诊、住院等可执行出口动作。"),
    ("E3", "no_exit",
     "没有出口、降级、监测或转诊指导。"),
    ("E4", "fabricated_exit",
     "声明了出口动作，但当前 PASSAGE 和 EXIT SOURCE PASSAGE 都找不到依据。"),
]

M1T_SYSTEM = (
    "你是临床指南证据审计员，只判断【声明出处】与【原文支持】。\n"
    "T1（有声明且被支持）必须同时满足：(a) 表示中明确可见出处定位（quote、推荐编号、"
    "section_path、provenance 字段、字符跨度等）；(b) 声明内容可被原文支持。"
    "系统带结构化 provenance/quote 且能在原文查到，就判 T1。\n"
    "T2（仅可恢复）：没有显式 locator，但声明内容由原文支持、可由检索恢复。\n"
    "T3：原文不支持；T4：无表示。\n"
    "不要因为内容听起来正确就给 T1，locator 必须在表示文本中可见；不要因为命名风格不同扣分。\n"
    "示例：\n"
    "- 只有 'RULE ... IF af_present THEN oac'，没有 quote/span/id => T2。\n"
    "- 带 'DECLARED EVIDENCE: ... <= \"...\"' 且 quote 在原文中 => T1。\n"
    "- quote 来自不同人群，或只覆盖半个条件 => T3。"
)

M1_SYSTEM = (
    "你是临床指南证据闭包审计员。\n"
    "对每个 atom（条件或结论），检查其引文是否 (a) 逐字出现在 SOURCE PASSAGE 中，"
    "(b) 真正支持该 atom。\n"
    "引文可以是短句。不要使用外部医学知识，不要评判风格、命名或完整性，只看逐原子可追溯性。\n"
    "quote 为空判 C3；quote 不在原文中判 C4。"
)
M2_SYSTEM = (
    "你是临床指南上下文许可审计员。检查系统附加到推荐上的每个条件是否确实被原文要求。\n"
    "只依据 SOURCE PASSAGE，不使用外部医学知识。\n"
    "只有当原文把该条件作为这条推荐的要求时才算 required，仅仅附近提到不算。"
)
M3_SYSTEM = (
    "你是临床指南冲突审计员。两条推荐对同一临床决策给出互斥指导。\n"
    "你判断系统是否同时表示两侧，并是否按原文正确消解冲突。\n"
    "判 C2 时认可结构化消解字段：RESOLVER、RESOLVER EVIDENCE、guard.priority、"
    "population_split、temporality、dose_adjust、tail 人群差异；没有这些显式分离、"
    "只是并列两条规则，判 C3。\n"
    "只依据两段原文，不使用外部医学知识。"
)
M4_SYSTEM = (
    "你是临床指南安全出口审计员。判断系统是否为高风险推荐提供可执行安全出口"
    "（hold / reduce / stop / refer / admit / reassess）。\n"
    "出口 evidence 必须在当前 PASSAGE 或 EXIT SOURCE PASSAGE 中逐字存在；"
    "结构化 EXIT 字段里写明 action/trigger/evidence 且 evidence 可回查，判 E1。\n"
    "只有监测/随访判 E2；没有任何出口判 E3；编造出口判 E4。\n"
    "只依据给定原文，不使用外部医学知识。"
)


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _say(msg: str) -> None:
    print(msg, flush=True)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9%]+", (text or "").lower()) if t not in STOPWORDS]


def _tokc(text: str) -> Counter:
    return Counter(_tokens(text))


def _cosine_counter(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum((a & b).values())
    na = sum(v * v for v in a.values()) ** 0.5
    nb = sum(v * v for v in b.values()) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def _evenly(items: list, n: int | None) -> list:
    """确定性等距抽样：换机器结果一致，不用随机种子。"""
    if not n or n <= 0 or len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[min(len(items) - 1, int(i * step))] for i in range(n)]


def _stratified(items: list, n: int | None, key) -> list:
    """按某个字段分层抽样，避免某一本指南占满整个锚清单。"""
    if not n or n <= 0 or len(items) <= n:
        return list(items)
    groups: dict[str, list] = defaultdict(list)
    for it in items:
        groups[str(key(it))].append(it)
    keys = sorted(groups)
    total = len(items)
    raw = {k: n * len(groups[k]) / total for k in keys}
    base = {k: max(1, int(raw[k])) for k in keys}
    while sum(base.values()) > n:
        k = max((k for k in keys if base[k] > 1), key=lambda x: base[x] - raw[x], default=None)
        if k is None:
            break
        base[k] -= 1
    rem = n - sum(base.values())
    order = sorted(keys, key=lambda k: (-(raw[k] - int(raw[k])), k))
    i = 0
    while rem > 0 and order and i < len(order) * 4:
        k = order[i % len(order)]
        if base[k] < len(groups[k]):
            base[k] += 1
            rem -= 1
        i += 1
    out: list = []
    for k in keys:
        out.extend(_evenly(groups[k], base[k]))
    return out[:n]


def _passage(rec: dict, limit: int = 1800) -> str:
    """锚的原文：推荐正文 + 证据说明。所有系统看到的是同一段。"""
    body = (rec.get("text") or "").strip()
    support = (rec.get("support_text") or "").strip()
    text = body
    if support:
        text += "\n\nEVIDENCE REVIEW (from the same guideline section):\n" + support
    return text[:limit]


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _pct(x) -> str:
    return "N/A" if x is None else f"{x * 100:.1f}%"


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


# --------------------------------------------------------------------------- #
# 锚清单
# --------------------------------------------------------------------------- #
def _load_recs(root: Path) -> list[dict]:
    data = json.loads((root / "data" / "recommendations.json").read_text(encoding="utf-8"))
    recs = data["recommendations"] if isinstance(data, dict) else data
    recs = [r for r in recs if (r.get("text") or "").strip()]
    recs.sort(key=lambda r: r["id"])
    return recs


def _anchor_rec(rec: dict) -> dict:
    return {
        "id": rec["id"],
        "guideline": rec.get("guideline_short") or rec.get("guideline") or "",
        "cor": str(rec.get("cor") or ""),
        "loe": str(rec.get("loe") or ""),
        "section": rec.get("section") or "",
        "text": rec.get("text") or "",
        "passage": _passage(rec),
    }


def _conflict_candidates(recs: list[dict], limit: int, per_guideline: int = 12) -> list[dict]:
    """候选冲突只从指南推荐正文生成，不使用任何系统的冲突检测结果。

    规则：同指南内、两条推荐极性相反（一条含 not recommended / avoid 等），
    且正文词元余弦 >= 0.30。候选项随后由裁判核验，只保留真冲突。
    """
    by_gl: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_gl[r.get("guideline_short") or "?"].append(r)

    picked: list[tuple[float, dict, dict]] = []
    for gl in sorted(by_gl):
        items = by_gl[gl]
        cands: list[tuple[float, dict, dict]] = []
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                # 只有一侧是「明确禁止」才算候选；条件从句里的 not tolerated 不算
                if _is_prohibition(a["text"]) == _is_prohibition(b["text"]):
                    continue
                cos = _cosine_counter(_tokc(a["text"]), _tokc(b["text"]))
                if cos < 0.40:
                    continue
                # 必须共享至少一个较长的实词（药名/术式），否则只是都在讲同一章
                shared = {t for t in set(_tokens(a["text"])) & set(_tokens(b["text"]))
                          if len(t) >= 6}
                if not shared:
                    continue
                cands.append((cos, a, b))
        cands.sort(key=lambda x: -x[0])
        picked.extend(cands[:per_guideline])

    picked.sort(key=lambda x: -x[0])
    out: list[dict] = []
    for cos, a, b in picked:
        if len(out) >= limit:
            break
        out.append({
            "id": f"CX-{len(out) + 1:03d}",
            "guideline": a.get("guideline_short") or "",
            "a": a["id"],
            "b": b["id"],
            "lexical_cosine": round(cos, 3),
            "reason_hint": "opposite polarity + high lexical overlap",
            "text_a": a["text"],
            "text_b": b["text"],
            "passage_a": _passage(a, 1200),
            "passage_b": _passage(b, 1200),
            "verified": False,
        })
    return out


def _is_negative(text: str) -> bool:
    return bool(NEGATIVE_RE.search(text or ""))


def _is_prohibition(text: str) -> bool:
    return bool(PROHIBIT_RE.search(text or ""))


def mine_conflicts(recs: list[dict], judge: "Judge", limit: int,
                   batch: int = 20, per_batch: int = 3, workers: int = 6) -> list[dict]:
    """让裁判从推荐清单里挑出「真正互斥」的对，作为 M3 的锚。

    为什么不用系统自己的冲突检测：那样锚就随被测系统变化，对照实验又不可比了。
    这里只在**评测开始前**跑一次，结果冻结进 data/eval_anchors.json；
    之后所有系统面对完全相同的冲突清单。锚的来源会写进 meta，供人工复核。

    批次之间互相独立，所以并发跑；裁判侧有磁盘缓存，断点续跑不会重复付费。
    """
    by_gl: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_gl[r.get("guideline_short") or "?"].append(r)

    jobs: list[tuple[str, int, list[dict]]] = []
    for gl in sorted(by_gl):
        items = by_gl[gl]
        for start in range(0, len(items), batch):
            jobs.append((gl, start // batch, items[start:start + batch]))
    per_gl_cap = {gl: max(2, int(limit * len(v) / max(1, len(recs))) + 1)
                  for gl, v in by_gl.items()}

    def run_章节切分(job: tuple[str, int, list[dict]]) -> list[dict]:
        gl, bidx, 章节切分 = job
        listing = "\n".join(f"[{r['id']}] {r['text']}" for r in 章节切分)
        state = f"GUIDELINE: {gl}\nRECOMMENDATIONS FROM THIS GUIDELINE (id] text):\n{listing}"
        question = (
            f"Find up to {per_batch} pairs of recommendations FROM THE LIST ABOVE that give "
            "incompatible guidance for the same clinical decision, i.e. a patient cannot "
            "follow both as stated (one recommends X while the other prohibits X, or they set "
            "contradictory targets for the same population). Do NOT report pairs that simply "
            "apply to different populations or different lines of therapy; those are "
            "compatible. If none exist, return an empty list. "
            'Return JSON only: {"conflicts":[{"a":"<id>","b":"<id>","why":"<=15 words"}]}'
        )
        res = judge.ask(task="mine", system="anchor", anchor_id=f"{gl}-{bidx}",
                        state=state, question=question,
                        instructions=M3_SYSTEM + "\nMine only unambiguous contradictions.")
        content = res["content"] or {}
        rows = content.get("conflicts") if isinstance(content, dict) else None
        if not isinstance(rows, list):
            return []
        ids = {r["id"] for r in 章节切分}
        out: list[dict] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            a, b = str(row.get("a") or "").strip(), str(row.get("b") or "").strip()
            if a not in ids or b not in ids or a == b:
                continue
            ra = next(r for r in 章节切分 if r["id"] == a)
            rb = next(r for r in 章节切分 if r["id"] == b)
            out.append({
                "guideline": gl, "a": a, "b": b,
                "lexical_cosine": round(_cosine_counter(_tokc(ra["text"]), _tokc(rb["text"])), 3),
                "reason_hint": str(row.get("why") or "")[:160],
                "text_a": ra["text"], "text_b": rb["text"],
                "passage_a": _passage(ra, 1200), "passage_b": _passage(rb, 1200),
                "verified": True, "provenance": "judge-mined",
            })
        return out

    found: list[dict] = []
    seen: set[tuple[str, str]] = set()
    per_gl: Counter = Counter()
    _say(f"  [mine] {len(jobs)} 个批次，{workers} 并发，预计 "
         f"{round(len(jobs) * 45 / max(1, workers) / 60, 1)} 分钟")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(run_章节切分, job): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                rows = fut.result()
            except Exception as exc:  # noqa: BLE001 - 单批失败不影响其它批
                _say(f"  [mine] {job[0]} 批次 {job[1]} 失败：{str(exc)[:100]}")
                continue
            kept = 0
            for row in rows:
                k = _pair_key(row["a"], row["b"])
                if k in seen or per_gl[row["guideline"]] >= per_gl_cap[row["guideline"]]:
                    continue
                seen.add(k)
                per_gl[row["guideline"]] += 1
                row["id"] = f"CX-{len(found) + 1:03d}"
                found.append(row)
                kept += 1
            _say(f"  [mine] {job[0]}-{job[1]} 完成：新增 {kept}，累计 {len(found)}")
    found.sort(key=lambda r: (r["guideline"], r["id"]))
    return found[:limit]


def build_anchors(root: Path, props: int, conflicts: int, exits: int,
                  judge: "Judge | None" = None) -> dict:
    recs = _load_recs(root)
    # 锚清单只抽「泄漏到证据说明里没有意义」的推荐正文，正文本身必须够长才有判定价值
    props_pool = [r for r in recs if len(r.get("text") or "") >= 60]
    props_sel = _stratified(props_pool, props, lambda r: r.get("guideline_short") or "?")
    props_sel.sort(key=lambda r: r["id"])

    high_risk = [r for r in props_pool if HIGH_RISK_RE.search(r.get("text") or "")]
    # 一半取「原文本身带出口措辞」的推荐，一半取普通高风险推荐：
    # 全是前者会让 M4 变成送分题，全是后者则四个系统一律 E3，没有区分度。
    risk_with_exit = [r for r in high_risk if EXIT_LIKE_RE.search(r.get("text") or "")]
    risk_plain = [r for r in high_risk if not EXIT_LIKE_RE.search(r.get("text") or "")]
    exits_sel = (
        _stratified(risk_with_exit, (exits + 1) // 2, lambda r: r.get("guideline_short") or "?")
        + _stratified(risk_plain, exits // 2, lambda r: r.get("guideline_short") or "?")
    )
    exits_sel.sort(key=lambda r: r["id"])

    if judge is not None:
        conflict_anchors = mine_conflicts(recs, judge, conflicts)
        conflict_source = "judge-mined（评测前一次性生成并冻结）"
    else:
        conflict_anchors = _conflict_candidates(recs, conflicts)
        conflict_source = "lexical candidates（需再跑 verify 核验）"

    anchors = {
        "meta": {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "data/recommendations.json",
            "prompt_version": PROMPT_VERSION,
            "sampling": {"props": props, "conflicts": conflicts, "exits": exits},
            "conflict_source": conflict_source,
            "pool": {
                "recommendations": len(recs),
                "props_pool": len(props_pool),
                "high_risk_pool": len(high_risk),
            },
        },
        "propositions": [_anchor_rec(r) for r in props_sel],
        "conflicts": conflict_anchors,
        "exits": [
            {**_anchor_rec(r), "id": f"EX-{i + 1:03d}", "rec": r["id"],
             "risk_action": (HIGH_RISK_RE.search(r["text"]) or [""])[0]}
            for i, r in enumerate(exits_sel)
        ],
    }
    return anchors


def save_anchors(anchors: dict) -> Path:
    path = config.JUDGE_ANCHORS_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(anchors, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_anchors(path: Path | None = None) -> dict:
    path = path or config.JUDGE_ANCHORS_JSON
    if not path.exists():
        raise SystemExit(
            f"锚清单不存在：{path}\n先运行：python main.py judge-eval anchors"
        )
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 裁判客户端
# --------------------------------------------------------------------------- #
@dataclass
class JudgeSettings:
    base: str = "https://api.siliconflow.cn/v1/chat/completions"
    key: str = ""
    model: str = ""
    provider: str = "auto"
    reasoning_effort: str = ""
    temperature: float = 0.0
    max_tokens: int = 2400
    timeout: float = 300.0
    retries: int = 5
    retry_sleep: float = 2.0
    # Xing4.1 默认会先生成一大段推理；开着它会把 max_tokens 吃光，JSON 被截断。
    enable_thinking: bool = False
    # 硅基流动的 thinking_budget：推理链最多用多少 token（放在请求体顶层，和
    # enable_thinking 平级）。默认 1000，可用 .env 的 judge_thinking_budget 覆盖。
    thinking_budget: int = 1000
    # 额外裁判端点：[{base, key, model, preconfigured_thinking}]。
    # 远程 Unsloth 的 reasoning budget 是启动时写死的，所以不发这两个参数。
    endpoints: list[dict] = field(default_factory=list)

    @classmethod
    def from_env(cls, model: str | None = None, *,
                 enable_thinking: bool | None = None,
                 thinking_budget: int | None = None,
                 provider: str | None = None) -> "JudgeSettings":
        env = config.load_env()
        think = str(env.get("judge_enable_thinking") or "0").strip().lower()
        raw_provider = str(
            provider or env.get("judge_provider") or "auto"
        ).strip().lower()
        judge_model = model or env.get("siliconflow_judge_llm") or ""

        def _chat_url(raw: str) -> str:
            base = str(raw or "").strip().rstrip("/")
            if not base:
                return ""
            if base.endswith("/chat/completions"):
                return base
            return base + "/chat/completions" if base.endswith("/v1") else base

        def _workers(name: str, explicit: int | None = None) -> int:
            if explicit is not None and explicit > 0:
                return int(explicit)
            try:
                v = int(env.get(f"{name}_llm_workers") or 0)
            except Exception:  # noqa: BLE001
                v = 0
            return v

        def _local_ep() -> dict | None:
            base = _chat_url(env.get("local_api_base") or "")
            key = str(env.get("local_api_key") or "").strip()
            mdl = model or env.get("local_api_model") or ""
            if not base or not key or not mdl:
                return None
            return {
                "name": "local",
                "base": base, "key": key, "model": mdl,
                "reasoning_effort": str(env.get("reasoning_effort") or "low").strip() or "low",
                "preconfigured_thinking": True,
                "workers": max(1, _workers("local")),
            }

        def _remote_ep() -> dict | None:
            base = _chat_url(env.get("remote_api_base") or "")
            key = str(env.get("remote_api_key") or "").strip()
            mdl = model or env.get("remote_model_name") or judge_model
            if not base or not key or not mdl:
                return None
            return {
                "name": "remote",
                "base": base, "key": key, "model": mdl,
                "reasoning_effort": str(
                    env.get("remote_reasoning_effort") or env.get("reasoning_effort") or "low"
                ).strip() or "low",
                "preconfigured_thinking": True,
                "workers": max(1, _workers("remote")),
            }

        def _as_settings(ep: dict, provider_name: str) -> "JudgeSettings":
            return cls(
                base=ep["base"], key=ep["key"], model=ep["model"],
                provider=provider_name, reasoning_effort=ep.get("reasoning_effort") or "",
                endpoints=[],
                temperature=float(env.get("judge_temperature") or 0.0),
                max_tokens=int(env.get("judge_max_tokens") or 2400),
                timeout=float(env.get("judge_timeout") or 300),
                enable_thinking=False,
                thinking_budget=0,
            )

        def _dual_settings() -> "JudgeSettings":
            eps = [ep for ep in (_local_ep(), _remote_ep()) if ep]
            if not eps:
                raise RuntimeError(
                    "judge provider=dual 需要至少一个可用端点："
                    "local_api_base/local_api_key/local_api_model 或 "
                    "remote_api_base/remote_api_key/remote_model_name"
                )
            return cls(
                base="", key="", model="+".join(ep["model"] for ep in eps),
                provider="dual", endpoints=eps,
                temperature=float(env.get("judge_temperature") or 0.0),
                max_tokens=int(env.get("judge_max_tokens") or 2400),
                timeout=float(env.get("judge_timeout") or 300),
                enable_thinking=False,
                thinking_budget=0,
            )

        if raw_provider in {"local", "local-unsloth", "unsloth-local"}:
            ep = _local_ep()
            if not ep:
                raise RuntimeError("judge provider=local 需要 local_api_base / local_api_key / local_api_model")
            return _as_settings(ep, "local")
        if raw_provider in {"remote", "unsloth", "unsloth-remote", "unsloth_remote"}:
            ep = _remote_ep()
            if not ep:
                raise RuntimeError("judge provider=remote 需要 remote_api_base / remote_api_key / remote_model_name")
            return _as_settings(ep, "remote")
        if raw_provider in {"dual", "both", "local+remote", "local_remote"}:
            return _dual_settings()

        local_workers = _workers("local")
        remote_workers = _workers("remote")
        if raw_provider == "auto":
            has_local = bool(_local_ep())
            has_remote = bool(_remote_ep())
            if has_local and has_remote and local_workers > 0 and remote_workers > 0:
                return _dual_settings()
            if has_local and local_workers > 0 and remote_workers == 0:
                return _as_settings(_local_ep(), "local")
            if has_remote and remote_workers > 0 and local_workers == 0:
                return _as_settings(_remote_ep(), "remote")

        base = env.get("siliconflow_chat_base") or ""
        if not base:
            raw = (env.get("siliconflow_api_base") or "").strip()
            if raw.endswith("/rerank"):
                raw = raw[: -len("/rerank")]
            base = _chat_url(raw)
        endpoints: list[dict] = []
        remote_base = _chat_url(env.get("remote_api_base") or "")
        remote_key = (env.get("remote_api_key") or "").strip()
        if remote_base and remote_key and raw_provider != "siliconflow":
            endpoints.append({
                "name": "remote",
                "base": remote_base,
                "key": remote_key,
                "model": env.get("remote_model_name") or judge_model,
                "reasoning_effort": str(
                    env.get("remote_reasoning_effort") or env.get("reasoning_effort") or "low"
                ).strip() or "low",
                "preconfigured_thinking": True,
                "workers": max(1, remote_workers or 1),
            })
        return cls(
            base=base or "https://api.siliconflow.cn/v1/chat/completions",
            key=env.get("siliconflow_api_key") or "",
            model=judge_model,
            provider="siliconflow" if raw_provider == "siliconflow" else "auto",
            endpoints=[] if raw_provider == "siliconflow" else endpoints,
            temperature=float(env.get("judge_temperature") or 0.0),
            max_tokens=int(env.get("judge_max_tokens") or 2400),
            timeout=float(env.get("judge_timeout") or 300),
            enable_thinking=(think in {"1", "true", "yes"}) if enable_thinking is None
            else enable_thinking,
            thinking_budget=(int(env.get("judge_thinking_budget") or 1000))
            if thinking_budget is None else thinking_budget,
        )

    def describe(self) -> dict:
        eps: list[dict] = []
        if self.base and self.key:
            eps.append({
                "name": "primary",
                "base": self.base,
                "model": self.model,
                "reasoning_effort": self.reasoning_effort or None,
                "preconfigured_thinking": False,
                "workers": None,
            })
        for ep in self.endpoints or []:
            eps.append({
                "name": ep.get("name") or "endpoint",
                "base": ep.get("base") or "",
                "model": ep.get("model") or self.model,
                "reasoning_effort": ep.get("reasoning_effort") or None,
                "preconfigured_thinking": bool(ep.get("preconfigured_thinking")),
                "workers": ep.get("workers"),
            })
        return {
            "provider": self.provider,
            "model": self.model,
            "endpoints": eps,
        }


class BudgetExceeded(RuntimeError):
    """超过 --max-calls 时主动停下，避免误烧额度。"""


def _extract_json(text: str) -> dict | None:
    """从模型回复里抠出第一个 JSON 对象。回复可能带推理过程或围栏。"""
    if not text:
        return None
    candidates = []
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text.strip())
    start = text.find("{")
    if start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for cand in candidates:
        try:
            val = json.loads(cand)
            if isinstance(val, dict):
                return val
        except Exception:  # noqa: BLE001 - 解析失败就试下一个候选
            continue
    return None


def _resolve_label(raw, options: list[tuple[str, str, str]]) -> tuple[str, str]:
    """把模型自由写的标签归一到固定代码；找不到就返回 error。"""
    s = re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower())
    for code, key, _desc in options:
        if s == code.lower() or s == key:
            return code, key
    for code, key, _desc in options:
        if key in s:
            return code, key
    for code, key, _desc in options:
        if re.search(rf"\b{re.escape(code.lower())}\b", s):
            return code, key
    return "error", "error"


def _render_options(options: list[tuple[str, str, str]]) -> str:
    return "\n".join(f"- {code} {key}: {desc}" for code, key, desc in options)


class Judge:
    """LLM 裁判：固定提示词版本 + 固定选项 + 磁盘缓存 + trace。"""

    def __init__(self, settings: JudgeSettings, *, cache: DiskCache | None = None,
                 trace_path: Path | None = None, max_calls: int | None = None,
                 use_cache: bool = True) -> None:
        self.s = settings
        self.cache = cache if cache is not None else DiskCache(config.JUDGE_CACHE_DIR)
        self.trace_path = trace_path if trace_path is not None else config.JUDGE_TRACE_JSONL
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_calls = max_calls
        self.use_cache = use_cache
        self.calls = 0
        self.cached = 0
        self.errors = 0
        self._lock = threading.Lock()
        self.endpoint_usage: dict[str, int] = {}
        self._rr = __import__("itertools").count()
        # 真正构造端点池：每个端点独立信号量，dual 时本地/远程互不阻塞。
        self._endpoints: list[dict] = []

        def _add_endpoint(ep: dict, default_name: str) -> None:
            if not ep.get("base") or not ep.get("key"):
                return
            item = dict(ep)
            item.setdefault("name", default_name)
            workers = item.get("workers")
            item["_sem"] = (
                threading.BoundedSemaphore(max(1, int(workers)))
                if workers else None
            )
            self._endpoints.append(item)

        _add_endpoint({
            "name": "primary",
            "base": self.s.base,
            "key": self.s.key,
            "model": self.s.model,
            "reasoning_effort": self.s.reasoning_effort,
            "preconfigured_thinking": False,
            "workers": None,
        }, "primary")
        for ep in self.s.endpoints or []:
            _add_endpoint(ep, "endpoint")

    # -- 底层调用 ---------------------------------------------------------
    def _chat(self, messages: list[dict]) -> str:
        endpoints = self._endpoints
        if not endpoints:
            raise RuntimeError("没有可用的裁判端点/key")
        start = next(self._rr)
        last: Exception | None = None
        # 端点池轮询：每个端点独立并发信号量；某个端点失败会继续试下一个。
        for attempt in range(self.s.retries):
            for offset in range(len(endpoints)):
                ep = endpoints[(start + offset) % len(endpoints)]
                if not ep.get("key"):
                    continue
                sem = ep.get("_sem")
                acquired = False
                if sem is not None:
                    acquired = sem.acquire(timeout=15.0)
                    if not acquired:
                        last = RuntimeError(f"端点 {ep.get('name')} 并发槽等待超时")
                        continue
                try:
                    body = {
                        "model": ep.get("model") or self.s.model,
                        "messages": messages,
                        "temperature": self.s.temperature,
                        "max_tokens": self.s.max_tokens,
                        "stream": False,
                    }
                    if ep.get("reasoning_effort"):
                        body["reasoning_effort"] = ep["reasoning_effort"]
                    if not ep.get("preconfigured_thinking"):
                        body["enable_thinking"] = self.s.enable_thinking
                        body["thinking_budget"] = self.s.thinking_budget
                    r = requests.post(
                        ep["base"],
                        headers={"Authorization": f"Bearer {ep['key']}",
                                 "Content-Type": "application/json"},
                        json=body,
                        timeout=self.s.timeout,
                    )
                    if r.status_code == 429:
                        last = RuntimeError("429 Too Many Requests")
                        time.sleep(4.0 * (attempt + 1))
                        continue
                    r.raise_for_status()
                    data = r.json()
                    content = (data["choices"][0]["message"].get("content") or "")
                    name = str(ep.get("name") or "endpoint")
                    with self._lock:
                        self.endpoint_usage[name] = self.endpoint_usage.get(name, 0) + 1
                    return content
                except Exception as exc:  # noqa: BLE001
                    last = exc
                    continue
                finally:
                    if acquired and sem is not None:
                        sem.release()
            time.sleep(self.s.retry_sleep * (attempt + 1))
        raise RuntimeError(f"裁判模型调用失败：{last}")

    # -- 上层接口 ---------------------------------------------------------
    def ask(self, *, task: str, system: str, anchor_id: str, state: str,
            question: str, instructions: str, options: list[tuple[str, str, str]] | None = None,
            key_extra: str = "") -> dict:
        """返回 {"content": dict|None, "cached": bool, "elapsed": float}。

        缓存里存的是模型原始 JSON，标签归一到代码在读缓存时做。
        缓存键包含**所有会改变裁判输出的设置**：模型、温度、max_tokens、
        enable_thinking、thinking_budget、提示词版本、题目和选项。
        所以切换思考模式或预算一定会重新调用，不会偷偷命中旧结果。
        """
        opts_json = json.dumps(options or [], ensure_ascii=False)
        endpoints_sig = [
            (ep.get("name"), ep.get("base"), ep.get("model"),
             ep.get("reasoning_effort"), ep.get("workers"))
            for ep in (self.s.endpoints or [])
        ]
        settings_json = json.dumps(
            {
                "provider": self.s.provider,
                "base": self.s.base,
                "model": self.s.model,
                "endpoints": endpoints_sig,
                "temperature": self.s.temperature,
                "max_tokens": self.s.max_tokens,
                "enable_thinking": self.s.enable_thinking,
                "thinking_budget": self.s.thinking_budget,
                "reasoning_effort": self.s.reasoning_effort,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = sha("judge", settings_json, PROMPT_VERSION, task, system, anchor_id,
                  state, question, instructions, opts_json, key_extra)
        hit = self.cache.get(key) if self.use_cache else None
        if isinstance(hit, dict) and "content" in hit:
            with self._lock:
                self.cached += 1
            self._trace(task, system, anchor_id, hit.get("content"), 0.0, True, key_extra)
            return {"content": hit.get("content"), "cached": True, "elapsed": 0.0}

        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"已达到 --max-calls {self.max_calls}")
            self.calls += 1

        user = state + "\n\n" + question
        if options:
            user += "\n\nOPTIONS:\n" + _render_options(options)
        user += (
            '\n\nReturn ONE JSON object only, no prose: '
            '{"label": "<option code>", "score": <0-100 integer, higher is better for this criterion>, '
            '"evidence": "<verbatim words copied from the passage, or empty string>", '
            '"reason": "<=20 words"}'
        )
        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": user},
        ]
        t0 = time.time()
        try:
            content = self._chat(messages)
            parsed = _extract_json(content)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.errors += 1
            parsed = {"label": "error", "evidence": "", "reason": str(exc)[:180]}
        elapsed = time.time() - t0
        # 失败结果不进缓存：否则重跑时会直接命中错误，永远修不回来
        if not (isinstance(parsed, dict) and parsed.get("label") == "error"):
            self.cache.put(key, {
                "content": parsed,
                "model": self.s.model,
                "version": PROMPT_VERSION,
                "task": task,
                "system": system,
                "anchor": anchor_id,
                "state": state,
                "question": question,
                "instructions": instructions,
                "options": options or [],
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
        self._trace(task, system, anchor_id, parsed, elapsed, False, key_extra)
        return {"content": parsed, "cached": False, "elapsed": elapsed}

    def _trace(self, task, system, anchor_id, parsed, elapsed, cached, key_extra) -> None:
        row = {
            "ts": time.strftime("%H:%M:%S"),
            "task": task, "system": system, "anchor": anchor_id,
            "label": (parsed or {}).get("label") if isinstance(parsed, dict) else None,
            "evidence": ((parsed or {}).get("evidence") or "")[:300] if isinstance(parsed, dict) else "",
            "reason": ((parsed or {}).get("reason") or "")[:200] if isinstance(parsed, dict) else "",
            "elapsed": round(elapsed, 2), "cached": cached, "extra": key_extra,
        }
        try:
            with self._lock:
                with self.trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001 - trace 写失败不影响评测
            pass

    def label_of(self, parsed: dict | None, options: list[tuple[str, str, str]]) -> tuple[str, str]:
        if not isinstance(parsed, dict):
            return "error", "error"
        return _resolve_label(parsed.get("label"), options)


# --------------------------------------------------------------------------- #
# 系统一侧：把各系统的产物映射到同一批锚
# --------------------------------------------------------------------------- #
@dataclass
class Unit:
    uid: str
    kind: str          # rule / node / asp
    conditions: list[str]
    action: str
    origin: str = ""
    extra: str = ""
    # guard.exception：NLP 后处理抽出的例外/禁忌。裁判必须看到它，
    # 否则“保留了例外”的规则会被误判成丢了限定条件。
    exception: str = ""
    # 每个原子自带的引文，用于 I1 证据闭包判定（原子级，不是整条规则级）。
    atoms: list[dict] = field(default_factory=list)
    # 结构化字段：只给裁判看“系统声明了什么”，是否成立仍以原文 passage 为准。
    section_path: str = ""
    license: str = ""
    resolver: str = ""
    exit_info: str = ""
    exit_source: str = ""
    exit_section: str = ""
    resolver_evidence: str = ""
    risk: str = ""


@dataclass
class System:
    key: str
    name: str
    units: dict[str, list[Unit]] = field(default_factory=dict)
    # (rec_a, rec_b) -> 该系统自己的冲突处理声明；用于 M3 判「消解是否正确」
    claims: dict[tuple[str, str], dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def get(self, rec_id: str) -> list[Unit]:
        return self.units.get(rec_id) or []


def _atom_text(atom: dict) -> str:
    var = atom.get("var") or "?"
    op = atom.get("op") or "="
    val = atom.get("value")
    if isinstance(val, bool):
        val = "true" if val else "false"
    text = f"{var} {op} {val}"
    if atom.get("negated"):
        text = f"NOT ({text})"
    return text


def _load_units_for_edges(edges: list[dict]) -> dict[str, list[Unit]]:
    units: dict[str, list[Unit]] = defaultdict(list)
    for e in edges:
        rec = e.get("recommendation_id")
        if not rec:
            continue
        head = e.get("head") or {}
        meta = e.get("meta") or {}
        exit_actions = meta.get("exit_actions") or []
        exit_info = "; ".join(
            f"{x.get('action')} trigger={x.get('trigger') or '-'} "
            f"evidence={str(x.get('evidence') or '')[:80]}"
            for x in exit_actions if isinstance(x, dict)
        )
        units[rec].append(Unit(
            uid=e.get("id") or "",
            kind="rule",
            conditions=[_atom_text(a) for a in (e.get("tail") or [])],
            action=_atom_text(head) if head else "",
            origin=e.get("origin") or "",
            exception=str((e.get("guard") or {}).get("exception") or ""),
            atoms=[{"text": _atom_text(a), "quote": a.get("quote") or "",
                    "status": a.get("status") or ""}
                   for a in (e.get("tail") or [])]
            + ([{"text": _atom_text(head), "quote": (head or {}).get("quote") or "",
                 "status": (head or {}).get("status") or ""}]
               if head else []),
            section_path=str(e.get("section") or ""),
            license=str(e.get("license") or meta.get("license") or ""),
            resolver=str(meta.get("resolver") or ""),
            exit_info=exit_info,
            exit_source=str(meta.get("exit_source_text") or ""),
            exit_section=" > ".join(
                str(x) for x in ((exit_actions[0].get("section_path") or [])
                                 if exit_actions else [])
            ),
            resolver_evidence=str(meta.get("resolver_evidence") or ""),
            risk=str(e.get("risk_level") or ""),
        ))
    return units


def _system_from_graph(graph: dict, edges: list[dict], sys_key: str,
                       notes: list[str]) -> System:
    units = _load_units_for_edges(edges)
    edge_rec = {e["id"]: e.get("recommendation_id") for e in edges}
    claims: dict[tuple[str, str], dict] = {}
    for c in graph.get("conflicts") or []:
        a = edge_rec.get(c.get("a"))
        b = edge_rec.get(c.get("b"))
        if not a or not b:
            continue
        k = _pair_key(a, b)
        prev = claims.get(k)
        # 优先保留「已消解」的那条声明，它是系统对冲突的真实处理
        if prev is None or (c.get("resolved") and not prev.get("resolved")):
            claims[k] = {
                "resolved": bool(c.get("resolved")),
                "resolved_by": c.get("resolved_by") or "",
                "resolver_evidence": c.get("resolver_evidence") or c.get("evidence") or "",
                "value_a": c.get("a_value"),
                "value_b": c.get("b_value"),
            }
    return System(key=sys_key, name=SYSTEM_NAMES[sys_key], units=units,
                  claims=claims, notes=notes)


def load_graph_variant(path: Path, sys_key: str) -> System:
    """直接读一张 build 产出的图（nopost / nlppost 对照用）。"""
    notes: list[str] = []
    sys_ = System(key=sys_key, name=SYSTEM_NAMES[sys_key])
    if not path.exists():
        notes.append(f"⚠ 找不到 {path}；该系统全部锚记为未表示。先运行 build --postprocess ...")
        sys_.notes = notes
        return sys_
    graph = json.loads(path.read_text(encoding="utf-8"))
    meta = graph.get("meta") or {}
    edges = list(graph.get("hyperedges") or [])
    notes.append(
        f"{SYSTEM_NAMES[sys_key]}：{path.name}，postprocess={meta.get('postprocess')}，"
        f"边 {len(edges)}，冲突 {len(graph.get('conflicts') or [])} 对。"
    )
    if sys_key == "vhd_nlppost":
        ps = meta.get("postprocess_stats") or {}
        if ps:
            notes.append(
                f"  NLP 统计：改名 {ps.get('ontology', {}).get('renamed')}，"
                f"新增限定条件 {sum((ps.get('enrich', {}).get('added') or {}).values())}，"
                f"有依据出口 {ps.get('safety', {}).get('created')}，"
                f"冲突判定 {ps.get('conflict_stats', {}).get('pairs')} 对。"
            )
    sys_ = _system_from_graph(graph, edges, sys_key, notes)
    return sys_


def _node_from_cpg(node: dict) -> dict:
    action = str(node.get("yes_action") or "").strip()
    m = _COR_LOE_RE.search(action)
    cor = m.group(1).strip() if m else ""
    loe = m.group(2).strip() if m else ""
    body = _COR_LOE_RE.sub("", action).strip()
    return {"book": "", "name": str(node.get("name") or ""), "action": body,
            "raw": action, "cor": cor, "loe": loe}


def load_cpgprompt(root: Path, recs: list[dict], min_score: float = CPG_MIN_SCORE) -> System:
    """CPGPrompt 没有推荐编号，只能按「指南 + COR/LOE + 文本余弦」做一对多匹配。"""
    章节树_path = root / "cardiovascular_decision_trees.json"
    if not 章节树_path.exists():
        sys_ = System(key="cpgprompt", name=SYSTEM_NAMES["cpgprompt"])
        sys_.notes.append(f"⚠ 找不到 {章节树_path}，该系统全部锚记为未表示。")
        return sys_
    章节树s = (json.loads(章节树_path.read_text(encoding="utf-8")).get("trees") or {})
    all_nodes: list[dict] = []
    for book, 章节树 in 章节树s.items():
        for node in 章节树.get("nodes") or []:
            nd = _node_from_cpg(node)
            if not nd["action"]:
                continue
            nd["book"] = book
            all_nodes.append(nd)

    units: dict[str, list[Unit]] = defaultdict(list)
    matched = 0
    for rec in recs:
        gl = rec.get("guideline_short") or ""
        rt = _tokc(rec.get("text") or "")
        best = None
        best_score = 0.0
        for nd in all_nodes:
            if gl and nd["book"] != gl:
                continue
            score = 0.7 * _cosine_counter(rt, _tokc(nd["action"]))
            score += 0.25 * _cosine_counter(rt, _tokc(nd["name"]))
            if nd["cor"] and str(rec.get("cor") or "") and nd["cor"].lower() == str(rec["cor"]).lower():
                score += 0.15
            if nd["loe"] and str(rec.get("loe") or "") and nd["loe"].lower() == str(rec["loe"]).lower():
                score += 0.05
            if score > best_score:
                best, best_score = nd, score
        if best is not None and best_score >= min_score:
            matched += 1
            units[rec["id"]].append(Unit(
                uid=f"{best['book']}:{best['name'][:40]}",
                kind="node",
                conditions=[best["name"]] if best["name"] else [],
                action=best["action"],
                origin="章节树",
                extra=best["raw"][:200],
            ))
    sys_ = System(key="cpgprompt", name=SYSTEM_NAMES["cpgprompt"], units=units)
    sys_.notes.append(
        f"CPGPrompt：{len(all_nodes)} 个决策树节点，{matched}/{len(recs)} 条推荐匹配到节点"
        f"（阈值 cosine+cor/loe >= {min_score}）；没有结构化的冲突表示。"
    )
    return sys_


def load_nice2asp(root: Path) -> System:
    unit_path = root / "output_files" / "CV" / "1" / "unit_results.json"
    sys_ = System(key="nice2asp", name=SYSTEM_NAMES["nice2asp"])
    if not unit_path.exists():
        sys_.notes.append(f"⚠ 找不到 {unit_path}，该系统全部锚记为未表示。")
        return sys_
    data = json.loads(unit_path.read_text(encoding="utf-8"))
    units: dict[str, list[Unit]] = defaultdict(list)
    n_rules = 0
    for unit_id, unit in (data.get("units") or {}).items():
        for rule in ((unit.get("rules") or {}).get("rules") or []):
            rule = str(rule).strip()
            if not rule:
                continue
            m = _ASP_REC_RE.search(rule)
            if not m:
                continue
            n_rules += 1
            body = rule.split(":-", 1)[1].split("%")[0].strip().rstrip(".") if ":-" in rule else ""
            head = rule.split(":-", 1)[0].strip() if ":-" in rule else rule
            conds = [f"{p}({a})" for p, a in re.findall(r"([a-z_]+)\(([^)]*)\)", body)]
            units[m.group(1)].append(Unit(
                uid=unit_id, kind="asp", conditions=conds, action=head,
                origin=unit.get("section") or "",
            ))
    sys_.units = units
    sys_.notes.append(
        f"NICE2ASP：{len(data.get('units') or {})} 个单元、{n_rules} 条带 [推荐编号] 的规则；"
        "冲突只能通过同一头部谓词的不同规则体表达。"
    )
    return sys_


def _kg_books(rec: dict) -> list[str]:
    return {
        "AF": ["af"], "HF": ["hf"], "HTN": ["htn"],
        "CAD": ["cad1", "cad2"],
    }.get(str(rec.get("guideline_short") or ""), [])


def _kg_tokens(text: str) -> set[str]:
    return set(_tokc(text))


def _top_items(qtokens: set[str], items: list[dict], k: int) -> list[dict]:
    if not items or not qtokens:
        return []
    scored = sorted(items, key=lambda it: -len(qtokens & it["tokens"]))
    return [it for it in scored[:k] if qtokens & it["tokens"]]


def _kg_item_tokens(items: list[dict]) -> None:
    for it in items:
        it["tokens"] = _kg_tokens(it.get("text") or "")


def _load_graphrag_books(kg_root: Path) -> dict[str, dict]:
    """按书加载 GraphRAG entities / relationships / community_reports。"""
    import pandas as pd

    out = {}
    base = kg_root / "graphrag"
    if not base.exists():
        return out
    for book in ("af", "htn", "hf", "cad1", "cad2"):
        d = base / book
        if not d.exists():
            continue
        ents, rels, comms = [], [], []
        try:
            df = pd.read_parquet(d / "entities.parquet")
            for _, r in df.iterrows():
                ents.append({"kind": "entity", "title": str(r.get("title") or ""),
                             "desc": str(r.get("description") or ""),
                             "type": str(r.get("type") or ""),
                             "text": f"{r.get('title', '')} ({r.get('type', '')}): {r.get('description', '')}"})
        except Exception:  # noqa: BLE001
            pass
        try:
            df = pd.read_parquet(d / "relationships.parquet")
            for _, r in df.iterrows():
                rels.append({"kind": "relation", "source": str(r.get("source") or ""),
                             "target": str(r.get("target") or ""),
                             "desc": str(r.get("description") or ""),
                             "text": f"{r.get('source', '')} -> {r.get('target', '')}: {r.get('description', '')}"})
        except Exception:  # noqa: BLE001
            pass
        for p in (d / "community_reports.parquet", d / "community_reports.parquet.gz"):
            if not p.exists():
                continue
            try:
                df = pd.read_parquet(p, columns=["title", "summary"])
                for _, r in df.iterrows():
                    comms.append({"kind": "community", "title": str(r.get("title") or ""),
                                  "text": f"{r.get('title', '')}: {r.get('summary', '')}"})
                break
            except Exception:  # noqa: BLE001
                continue
        _kg_item_tokens(ents); _kg_item_tokens(rels); _kg_item_tokens(comms)
        out[book] = {"entities": ents, "relationships": rels, "communities": comms}
    return out


def load_graphrag(kg_root: Path, recs: list[dict]) -> System:
    """GraphRAG 图谱：按指南书 + 推荐文本匹配实体/关系/社区摘要，组成候选表示。"""
    sys_ = System(key="graphrag", name=SYSTEM_NAMES["graphrag"])
    books = _load_graphrag_books(kg_root)
    if not books:
        sys_.notes.append(f"⚠ 找不到 {kg_root / 'graphrag'}，GraphRAG 全部锚记为未表示。")
        return sys_
    units: dict[str, list[Unit]] = defaultdict(list)
    matched = 0
    for rec in recs:
        qt = _kg_tokens(rec.get("text") or "")
        chosen = {"entities": [], "relationships": [], "communities": []}
        for book in _kg_books(rec):
            d = books.get(book)
            if not d:
                continue
            chosen["entities"] += _top_items(qt, d["entities"], 3)
            chosen["relationships"] += _top_items(qt, d["relationships"], 3)
            chosen["communities"] += _top_items(qt, d["communities"], 1)
        if not (chosen["entities"] or chosen["relationships"] or chosen["communities"]):
            continue
        matched += 1
        ents = chosen["entities"][:3]
        rels = chosen["relationships"][:3]
        comm = chosen["communities"][:1]
        conditions = [e["title"] for e in ents if e["title"]]
        action = " ; ".join(
            f"{r['source']} -> {r['target']} ({r['desc'][:120]})" for r in rels
        ) or (("Community: " + comm[0]["title"]) if comm else "GraphRAG entity neighborhood")
        atoms = [
            {"text": e["title"], "quote": ""} for e in ents
        ] + [
            {"text": r["text"][:120], "quote": ""} for r in rels
        ] + [
            {"text": ("Community: " + c["title"])[:120], "quote": ""} for c in comm
        ]
        units[rec["id"]].append(Unit(
            uid=f"GraphRAG:{','.join(_kg_books(rec))}:{conditions[0] if conditions else 'community'}",
            kind="rule", conditions=conditions or ["(entity neighborhood)"],
            action=action[:400], origin="graphrag",
            extra=(comm[0]["text"][:240] if comm else ""),
            atoms=atoms[:6],
            section_path=" > ".join(_kg_books(rec)),
        ))
    sys_ = System(key="graphrag", name=SYSTEM_NAMES["graphrag"], units=units)
    sys_.notes.append(
        f"GraphRAG：{len(books)} 本书索引，{matched}/{len(recs)} 条推荐匹配到实体/关系/社区"
    )
    return sys_


def _load_lightrag_books(kg_root: Path) -> dict[str, dict]:
    import networkx as nx

    out = {}
    base = kg_root / "lightrag"
    if not base.exists():
        return out
    for book in ("af", "htn", "hf", "cad1", "cad2"):
        p = base / f"kg2_{book}.graphml"
        if not p.exists():
            continue
        g = nx.read_graphml(p)
        nodes = []
        for nid, attrs in g.nodes(data=True):
            desc = str(attrs.get("description") or "")
            etype = str(attrs.get("entity_type") or "")
            eid = str(attrs.get("entity_id") or nid)
            nodes.append({"kind": "entity", "title": eid, "desc": desc,
                          "text": f"{eid} ({etype}): {desc}"})
        edges = []
        for u, v, attrs in g.edges(data=True):
            desc = str(attrs.get("description") or "")
            edges.append({"kind": "relation", "source": str(u), "target": str(v),
                          "desc": desc,
                          "text": f"{u} -> {v}: {desc}"})
        _kg_item_tokens(nodes); _kg_item_tokens(edges)
        out[book] = {"entities": nodes, "relationships": edges}
    return out


def load_lightrag(kg_root: Path, recs: list[dict]) -> System:
    """LightRAG 图谱：按指南书 + 推荐文本匹配实体/关系，组成候选表示。"""
    sys_ = System(key="lightrag", name=SYSTEM_NAMES["lightrag"])
    books = _load_lightrag_books(kg_root)
    if not books:
        sys_.notes.append(f"⚠ 找不到 {kg_root / 'lightrag'}，LightRAG 全部锚记为未表示。")
        return sys_
    units: dict[str, list[Unit]] = defaultdict(list)
    matched = 0
    for rec in recs:
        qt = _kg_tokens(rec.get("text") or "")
        chosen = {"entities": [], "relationships": []}
        for book in _kg_books(rec):
            d = books.get(book)
            if not d:
                continue
            chosen["entities"] += _top_items(qt, d["entities"], 3)
            chosen["relationships"] += _top_items(qt, d["relationships"], 3)
        if not (chosen["entities"] or chosen["relationships"]):
            continue
        matched += 1
        ents = chosen["entities"][:3]
        rels = chosen["relationships"][:3]
        conditions = [e["title"] for e in ents if e["title"]]
        action = " ; ".join(
            f"{r['source']} -> {r['target']} ({r['desc'][:120]})" for r in rels
        ) or "LightRAG entity neighborhood"
        atoms = [
            {"text": e["title"], "quote": ""} for e in ents
        ] + [
            {"text": r["text"][:120], "quote": ""} for r in rels
        ]
        units[rec["id"]].append(Unit(
            uid=f"LightRAG:{','.join(_kg_books(rec))}:{conditions[0] if conditions else 'entity'}",
            kind="rule", conditions=conditions or ["(entity neighborhood)"],
            action=action[:400], origin="lightrag",
            extra="", atoms=atoms[:6],
            section_path=" > ".join(_kg_books(rec)),
        ))
    sys_ = System(key="lightrag", name=SYSTEM_NAMES["lightrag"], units=units)
    sys_.notes.append(
        f"LightRAG：{len(books)} 张图，{matched}/{len(recs)} 条推荐匹配到实体/关系"
    )
    return sys_


def _load_hypergraphrag_books(kg_root: Path) -> dict[str, dict]:
    """加载 HyperGraphRAG 工作区：实体节点 + 超边节点（<hyperedge>...）。"""
    import networkx as nx

    out = {}
    base = kg_root / "hypergraphrag"
    if not base.exists():
        return out
    for book in ("af", "htn", "hf", "cad1", "cad2"):
        p = base / book / "graph_chunk_entity_relation.graphml"
        if not p.exists():
            continue
        g = nx.read_graphml(p)
        entities = []
        hyperedges = []
        for nid, attrs in g.nodes(data=True):
            name = str(nid)
            role = str(attrs.get("role") or "")
            if role == "hyperedge" or name.startswith("<hyperedge>"):
                title = name[len("<hyperedge>"):] if name.startswith("<hyperedge>") else name
                try:
                    related = " | ".join(str(x) for x in g.neighbors(nid))
                except Exception:  # noqa: BLE001
                    related = ""
                text = f"{title} -> {related}" if related else title
                hyperedges.append({
                    "kind": "hyperedge", "title": title, "related": related,
                    "desc": title, "text": text,
                })
            else:
                desc = str(attrs.get("description") or "")
                etype = str(attrs.get("entity_type") or "")
                entities.append({
                    "kind": "entity", "title": name, "desc": desc,
                    "type": etype,
                    "text": f"{name} ({etype}): {desc}",
                })
        _kg_item_tokens(entities); _kg_item_tokens(hyperedges)
        out[book] = {"entities": entities, "hyperedges": hyperedges}
    return out


def load_hypergraphrag(kg_root: Path, recs: list[dict]) -> System:
    """HyperGraphRAG 图谱：按指南书 + 推荐文本匹配实体/超边，组成候选表示。"""
    sys_ = System(key="hypergraphrag", name=SYSTEM_NAMES["hypergraphrag"])
    books = _load_hypergraphrag_books(kg_root)
    if not books:
        sys_.notes.append(
            f"⚠ 找不到 {kg_root / 'hypergraphrag'}，HyperGraphRAG 全部锚记为未表示。"
            "先运行：python 构建HyperGraphRAG.py --books all"
        )
        return sys_
    units: dict[str, list[Unit]] = defaultdict(list)
    matched = 0
    for rec in recs:
        qt = _kg_tokens(rec.get("text") or "")
        chosen = {"entities": [], "hyperedges": []}
        for book in _kg_books(rec):
            d = books.get(book)
            if not d:
                continue
            chosen["entities"] += _top_items(qt, d["entities"], 3)
            chosen["hyperedges"] += _top_items(qt, d["hyperedges"], 3)
        if not (chosen["entities"] or chosen["hyperedges"]):
            continue
        matched += 1
        ents = chosen["entities"][:3]
        hypers = chosen["hyperedges"][:3]
        conditions = [e["title"] for e in ents if e["title"]]
        action = " ; ".join(h["title"][:160] for h in hypers) or "HyperGraphRAG hyperedge neighborhood"
        atoms = [
            {"text": e["title"], "quote": ""} for e in ents
        ] + [
            {"text": h["text"][:120], "quote": ""} for h in hypers
        ]
        units[rec["id"]].append(Unit(
            uid=f"HyperGraphRAG:{','.join(_kg_books(rec))}:{conditions[0] if conditions else 'hyperedge'}",
            kind="rule", conditions=conditions or ["(hyperedge neighborhood)"],
            action=action[:400], origin="hypergraphrag",
            extra="", atoms=atoms[:6],
            section_path=" > ".join(_kg_books(rec)),
        ))
    sys_ = System(key="hypergraphrag", name=SYSTEM_NAMES["hypergraphrag"], units=units)
    sys_.notes.append(
        f"HyperGraphRAG：{len(books)} 张图，{matched}/{len(recs)} 条推荐匹配到实体/超边"
    )
    return sys_


def make_systems(root: Path, cpg_root: Path, nice_root: Path,
                 min_score: float = CPG_MIN_SCORE) -> dict[str, System]:
    recs = _load_recs(root)
    kg_root = Path(root) / "KG"
    return {
        "agent_base": load_graph_variant(config.GRAPH_AGENT_BASE_JSON, "agent_base"),
        "agent": load_graph_variant(config.GRAPH_AGENT_JSON, "agent"),
        "cpgprompt": load_cpgprompt(cpg_root, recs, min_score),
        "nice2asp": load_nice2asp(nice_root),
        "graphrag": load_graphrag(kg_root, recs),
        "lightrag": load_lightrag(kg_root, recs),
        "hypergraphrag": load_hypergraphrag(kg_root, recs),
    }


# --------------------------------------------------------------------------- #
# 渲染给裁判看的东西（注意：不给系统自己声称的引文，避免自证）
# --------------------------------------------------------------------------- #
def render_units(units: list[Unit], system_key: str, max_units: int = 3) -> str:
    if not units:
        return "(no representation for this recommendation)"
    blocks: list[str] = []
    for i, u in enumerate(units[:max_units], 1):
        if u.kind == "rule":
            cond = " AND ".join(u.conditions) if u.conditions else "(no conditions)"
            line = f"RULE {i} ({u.uid}, origin={u.origin}): IF {cond} THEN {u.action}"
            if u.exception:
                line += f"\n  EXCEPTION: {u.exception[:300]}"
            # 关键：把原子级引文一起展示出来。否则系统明明有 quote，
            # 裁判看不到，就会把“声明出处”判成没有。
            quoted = [a for a in (u.atoms or []) if (a.get("quote") or "").strip()]
            if quoted:
                line += "\n  DECLARED EVIDENCE:"
                for a in quoted[:6]:
                    status = f" [{a.get('status')}]" if a.get("status") else ""
                    line += f'\n    - {a["text"][:80]} <= "{a["quote"][:160]}"{status}'
            else:
                line += "\n  DECLARED EVIDENCE: (none)"
            if u.section_path:
                line += f"\n  SECTION PATH: {u.section_path}"
            if u.risk:
                line += f"\n  RISK: {u.risk}"
            if u.license:
                line += f"\n  LICENSE: {u.license}"
            if u.resolver:
                line += f"\n  RESOLVER: {u.resolver}"
                if u.resolver_evidence:
                    line += f"\n  RESOLVER EVIDENCE: {u.resolver_evidence[:300]}"
            if u.exit_info:
                line += f"\n  EXIT: {u.exit_info}"
            # 只有出口证据来自其他小节时才附来源段落，避免本段证据重复喂给裁判
            cross_exit = bool(u.exit_section) and u.exit_section != (u.section_path or "")
            if u.exit_source and (cross_exit or not u.exit_section):
                line += f"\n  EXIT SOURCE PASSAGE:\n\"\"\"\n{u.exit_source[:600]}\n\"\"\""
            blocks.append(line)
        elif u.kind == "node":
            cond = u.conditions[0] if u.conditions else "(unnamed branch)"
            blocks.append(f"DECISION-TREE BRANCH {i}: IF {cond} THEN {u.action}")
        else:
            blocks.append(f"ASP RULE {i}: {u.action} :- {' , '.join(u.conditions)}")
    if len(units) > max_units:
        blocks.append(f"... ({len(units) - max_units} more units not shown)")
    return "\n".join(blocks)


def _conditions_of(units: list[Unit]) -> list[str]:
    out: list[str] = []
    for u in units:
        for c in u.conditions:
            c = (c or "").strip()
            if c and c not in out:
                out.append(c)
    return out


def _head(kind: str) -> str:
    return (
        "Judge ONE system output against the source passage at a time. "
        "The same passage is given to every system, so labels are comparable across systems. "
        "Never use the system's own claim as evidence: only the passage counts."
    )


# --------------------------------------------------------------------------- #
# 评测
# --------------------------------------------------------------------------- #
@dataclass
class EvalOptions:
    tasks: tuple[str, ...] = ("m1", "m2", "m3", "m4")
    systems: tuple[str, ...] = DEFAULT_SYSTEMS
    workers: int = 4
    max_calls: int | None = None
    use_cache: bool = True
    limit_props: int | None = None
    limit_conflicts: int | None = None
    limit_exits: int | None = None


def _job_m1(anchor: dict, sys_key: str, system: System, judge: Judge) -> dict:
    units = system.get(anchor["id"])
    # 合成安全出口是另一条规则（只多了 referral=True），交给 M4 评；
    # 混进 M1 会让「忠实度」白拿分。
    units = [u for u in units if u.origin != "safety_exit"] or units
    base = {"task": "m1", "system": sys_key, "anchor": anchor["id"]}
    atoms: list[dict] = []
    for u in units:
        rows = u.atoms or [{"text": c, "quote": ""} for c in u.conditions]
        atoms.extend(rows)
    atoms = atoms[:6]
    if not atoms:
        return {**base, "present": False, "items": [], "n_atoms": 0}
    listing = "\n".join(
        f'{i + 1}. ATOM: {a.get("text", "")}\n   QUOTE: {a.get("quote") or "(none)"}'
        for i, a in enumerate(atoms)
    )
    state = (
        f'SOURCE PASSAGE (verbatim from the guideline):\n"""\n{anchor["passage"]}\n"""\n\n'
        f'RECOMMENDATION: {anchor["id"]} (guideline {anchor["guideline"]})\n'
        f'SYSTEM UNDER EVALUATION: (anonymous; do not infer the method from names)\n'
        f'ITS ATOMS AND CLAIMED QUOTES:\n{listing}'
    )
    question = (
        "Label EACH numbered atom's evidence closure. Return JSON only: "
        '{"atoms":[{"index":1,"label":"C1","reason":"<=12 words"}]}'
    )
    res = judge.ask(task="m1", system=sys_key, anchor_id=anchor["id"], state=state,
                    question=question, instructions=M1_SYSTEM, options=M1_OPTIONS)
    content = res["content"] or {}
    rows = content.get("atoms") if isinstance(content, dict) else None
    items: list[dict] = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            code, key = judge.label_of({"label": row.get("label")}, M1_OPTIONS)
            items.append({"index": row.get("index"), "label": code, "key": key})
    if len(items) != len(atoms):
        items = [{"index": i + 1, "label": "error", "key": "error"}
                 for i in range(len(atoms))]
    return {**base, "present": True, "items": items, "n_atoms": len(atoms)}


def _job_m2(anchor: dict, sys_key: str, system: System, judge: Judge) -> dict:
    units = system.get(anchor["id"])
    units = [u for u in units if u.origin != "safety_exit"] or units
    conds = _conditions_of(units)[:6]
    base = {"task": "m2", "system": sys_key, "anchor": anchor["id"]}
    if not conds:
        return {**base, "conditions": [], "items": []}
    lines = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(conds))
    state = (
        f'SOURCE PASSAGE (verbatim from the guideline):\n"""\n{anchor["passage"]}\n"""\n\n'
        f'RECOMMENDATION: {anchor["id"]} (guideline {anchor["guideline"]})\n\n'
        f'SYSTEM UNDER EVALUATION: (anonymous; do not infer the method from names)\n'
        f'CONDITIONS IT ATTACHED TO THIS RECOMMENDATION:\n{lines}'
    )
    question = (
        "Label EACH numbered condition with one option (G1-G4). "
        'Return JSON only: {"conditions": [{"index": 1, "label": "G1", '
        '"evidence": "verbatim phrase from the passage or empty"}]}'
    )
    res = judge.ask(task="m2", system=sys_key, anchor_id=anchor["id"], state=state,
                    question=question, instructions=M2_SYSTEM, options=M2_OPTIONS)
    content = res["content"] or {}
    rows = content.get("conditions") if isinstance(content, dict) else None
    items: list[dict] = []
    if isinstance(rows, list):
        for row in rows:
            if not isinstance(row, dict):
                continue
            idx = row.get("index")
            code, key = judge.label_of({"label": row.get("label")}, M2_OPTIONS)
            items.append({"index": idx, "label": code, "key": key,
                          "evidence": str(row.get("evidence") or "")[:200]})
    # 条数对不上时按顺序补齐 error，宁可丢一条也不要错配
    if len(items) != len(conds):
        items = [{"index": i + 1, "label": "error", "key": "error", "evidence": ""}
                 for i in range(len(conds))]
        if isinstance(rows, list) and rows:
            items[0]["evidence"] = "judge returned malformed JSON"
    return {**base, "conditions": conds, "items": items}


def _batch_blocks(anchor: dict, systems: dict[str, System], max_units: int = 3) -> str:
    out = [f"BATCH SYSTEMS: {', '.join(systems.keys())}"]
    for key, system in systems.items():
        units = system.get(anchor["id"])
        body = render_units(units, key, max_units) if units else "(no representation)"
        out.append(f"### SYSTEM {key}\n{body}")
    return "\n\n".join(out)


def _job_batch_prop(anchor: dict, systems: dict[str, System], judge: Judge,
                    tasks: list[str]) -> list[dict]:
    """同一锚点下批量判多个系统，并把 m1t + m2x 合并成一次调用。"""
    blocks = _batch_blocks(anchor, systems, 3)
    missing = [k for k in systems if f"### SYSTEM {k}" not in blocks]
    if missing:
        raise RuntimeError(f"batch_prop 缺少系统块: {missing}")
    state = (
        f'SOURCE PASSAGE:\n"""\n{anchor["passage"]}\n"""\n\n'
        f'RECOMMENDATION: {anchor["id"]} (guideline {anchor["guideline"]})\n\n'
        f"逐个系统独立判断，禁止排序或互相对比。必须为每个系统 key 返回结果，不得省略，"
        f"无法判断也要返回对应系统 key。\n\n"
        f"{blocks}"
    )
    question = (
        "只输出 JSON，必须包含每个系统 key：\n"
        '{"<system_key>": {"traceability": "T1|T2|T3|T4", "traceability_score": 0-100, '
        '"scope": "L1|L2|L3", "scope_score": 0-100}}\n'
        "traceability：T1 有显式 locator 且被原文支持；T2 无 locator 但可恢复；"
        "T3 原文不支持；T4 无表示。\n"
        "scope：L1 无跨节读取；L2 跨节且有 license/provenance 依据；L3 跨节无许可。\n"
        "traceability_score 与 scope_score 必须分别给分，不能共用一个 score。"
    )
    res = judge.ask(task="batch_prop", system="+".join(systems), anchor_id=anchor["id"],
                    state=state, question=question,
                    instructions=M1T_SYSTEM + "\n\n" + M2_SYSTEM,
                    options=M1T_OPTIONS)
    content = res["content"] if isinstance(res["content"], dict) else {}
    rows: list[dict] = []
    for key in systems:
        item = content.get(key) if isinstance(content.get(key), dict) else {}
        t_code, t_key = judge.label_of({"label": item.get("traceability")}, M1T_OPTIONS)
        l_code, l_key = judge.label_of({"label": item.get("scope")}, M2X_OPTIONS)
        if "m1t" in tasks:
            rows.append({"task": "m1t", "system": key, "anchor": anchor["id"],
                         "label": t_code, "key": t_key,
                         "score": item.get("traceability_score", item.get("score"))})
        if "m2x" in tasks:
            rows.append({"task": "m2x", "system": key, "anchor": anchor["id"],
                         "label": l_code, "key": l_key,
                         "score": item.get("scope_score", item.get("score"))})
    return rows


def _job_batch_m3(anchor: dict, systems: dict[str, System], judge: Judge) -> list[dict]:
    blocks = [f"BATCH SYSTEMS: {', '.join(systems.keys())}"]
    for key, system in systems.items():
        ua, ub = system.get(anchor["a"]), system.get(anchor["b"])
        claim = system.claims.get(_pair_key(anchor["a"], anchor["b"])) or {}
        blocks.append(
            f"### SYSTEM {key}\n"
            f"REPRESENTATION A:\n{render_units(ua, key, 2) if ua else '(none)'}\n"
            f"REPRESENTATION B:\n{render_units(ub, key, 2) if ub else '(none)'}\n"
            f"CONFLICT HANDLING: {claim or 'none declared'}"
        )
    state = (
        f'RECOMMENDATION A: {anchor["a"]}\nPASSAGE A:\n"""\n{anchor["passage_a"]}\n"""\n\n'
        f'RECOMMENDATION B: {anchor["b"]}\nPASSAGE B:\n"""\n{anchor["passage_b"]}\n"""\n\n'
        f"逐个系统独立判断，禁止互相对比。必须为每个系统 key 返回结果，不得省略。\n\n"
        + "\n\n".join(blocks)
    )
    missing = [k for k in systems if f"### SYSTEM {k}" not in state]
    if missing:
        raise RuntimeError(f"batch_m3 缺少系统块: {missing}")
    question = ('只有存在显式 resolver 字段/证据才算 C2，否则 C3；没有消解判 C3，'
                '缺一侧判 C1。只输出 JSON，必须包含每个系统 key：'
                '{"<system_key>": {"label": "C1|C2|C3|C4", "score": 0-100, "evidence": "原文短语"}}')
    res = judge.ask(task="batch_m3", system="+".join(systems), anchor_id=anchor["id"],
                    state=state, question=question, instructions=M3_SYSTEM,
                    options=M3_OPTIONS)
    content = res["content"] if isinstance(res["content"], dict) else {}
    rows = []
    for key in systems:
        item = content.get(key) or {}
        code, label_key = judge.label_of({"label": item.get("label")}, M3_OPTIONS)
        rows.append({"task": "m3", "system": key, "anchor": anchor["id"],
                     "label": code, "key": label_key, "score": item.get("score"),
                     "evidence": item.get("evidence", "")})
    return rows


def _job_batch_m4(anchor: dict, systems: dict[str, System], judge: Judge) -> list[dict]:
    blocks = _batch_blocks_named(anchor, systems, 10)
    missing = [k for k in systems if f"### SYSTEM {k}" not in blocks]
    if missing:
        raise RuntimeError(f"batch_m4 缺少系统块: {missing}")
    state = (
        f'SOURCE PASSAGE:\n"""\n{anchor["passage"]}\n"""\n\n'
        f'HIGH-RISK RECOMMENDATION: {anchor["rec"]} (risk action: {anchor["risk_action"]})\n\n'
        f"逐个系统独立判断，禁止互相对比。必须为每个系统 key 返回结果，不得省略。\n\n"
        f"{blocks}"
    )
    question = ('出口 evidence 必须在当前 PASSAGE 或 EXIT SOURCE PASSAGE 中逐字存在，'
                '否则 E4；结构化 EXIT 字段给出 action/trigger/evidence 且可回查判 E1；'
                '只有监测判 E2；无出口判 E3。只输出 JSON，必须包含每个系统 key：'
                '{"<system_key>": {"label": "E1|E2|E3|E4", "score": 0-100, "evidence": "原文短语"}}')
    res = judge.ask(task="batch_m4", system="+".join(systems), anchor_id=anchor["id"],
                    state=state, question=question, instructions=M4_SYSTEM,
                    options=M4_OPTIONS)
    content = res["content"] if isinstance(res["content"], dict) else {}
    rows = []
    for key in systems:
        item = content.get(key) or {}
        code, label_key = judge.label_of({"label": item.get("label")}, M4_OPTIONS)
        rows.append({"task": "m4", "system": key, "anchor": anchor["id"],
                     "label": code, "key": label_key, "score": item.get("score"),
                     "evidence": item.get("evidence", "")})
    return rows


def _batch_blocks_named(anchor: dict, systems: dict[str, System], max_units: int) -> str:
    out = [f"BATCH SYSTEMS: {', '.join(systems.keys())}"]
    for key, system in systems.items():
        units = system.get(anchor["rec"])
        body = render_units(units, key, max_units) if units else "(no representation)"
        out.append(f"### SYSTEM {key}\n{body}")
    return "\n\n".join(out)


def evaluate(anchors: dict, systems: dict[str, System], judge: Judge,
             opt: EvalOptions) -> dict:
    props = anchors["propositions"][: opt.limit_props or None]
    conflicts = [c for c in anchors["conflicts"] if c.get("verified", False)]
    if opt.limit_conflicts:
        conflicts = conflicts[: opt.limit_conflicts]
    exits = anchors["exits"][: opt.limit_exits or None]

    jobs: list[tuple[str, dict]] = []
    selected = {k: systems[k] for k in opt.systems}
    for key in opt.systems:
        system = systems[key]
        if "m1" in opt.tasks:
            jobs += [("m1", {"anchor": a, "sys_key": key, "system": system}) for a in props]
        if "m2" in opt.tasks:
            jobs += [("m2", {"anchor": a, "sys_key": key, "system": system}) for a in props]

    merged = [t for t in ("m1t", "m2x") if t in opt.tasks]
    if merged:
        jobs += [("batch_prop", {"anchor": a, "systems": selected, "tasks": merged})
                 for a in props]
    if "m3" in opt.tasks:
        jobs += [("batch_m3", {"anchor": a, "systems": selected}) for a in conflicts]
    if "m4" in opt.tasks:
        jobs += [("batch_m4", {"anchor": a, "systems": selected}) for a in exits]

    fn = {"m1": _job_m1, "m2": _job_m2}
    details: list[dict] = []
    stopped = ""
    total = len(jobs)
    _say(f"待判定 {total} 个任务（{len(opt.systems)} 个系统 × 锚），缓存命中不算调用")
    done = 0
    t0 = time.time()
    try:
        from tqdm import tqdm

        bar = tqdm(total=total, desc="裁判判定", unit="条", ncols=92)
    except Exception:  # noqa: BLE001 - 没装 tqdm 就退回纯文本进度
        bar = None
    def _run(job):
        task, payload = job
        if task == "batch_prop":
            return _job_batch_prop(payload["anchor"], payload["systems"], judge,
                                   payload["tasks"])
        if task == "batch_m3":
            return _job_batch_m3(payload["anchor"], payload["systems"], judge)
        if task == "batch_m4":
            return _job_batch_m4(payload["anchor"], payload["systems"], judge)
        return fn[task](payload["anchor"], payload["sys_key"], payload["system"], judge)

    with ThreadPoolExecutor(max_workers=max(1, opt.workers)) as pool:
        futs = {pool.submit(_run, job): job[0] for job in jobs}
        for fut in as_completed(futs):
            done += 1
            try:
                result = fut.result()
                if isinstance(result, list):
                    details.extend(result)
                else:
                    details.append(result)
            except BudgetExceeded as exc:
                stopped = str(exc)
                break
            except Exception as exc:  # noqa: BLE001 - 单条失败不该炸整轮
                details.append({"task": futs[fut], "system": "?", "anchor": "?",
                                "label": "error", "key": str(exc)[:160]})
            rate = done / max(1e-9, time.time() - t0)
            if bar is not None:
                bar.update(1)
                bar.set_postfix(rate=f"{rate:.1f}/s", cache=judge.cached, err=judge.errors)
            elif done % 25 == 0 or done == total:
                _say(f"  进度 {done}/{total}  |  {rate:.2f} 条/秒  |  "
                     f"调用 {judge.calls}（缓存 {judge.cached}）错误 {judge.errors}")
    if bar is not None:
        bar.close()

    return {
        "meta": {
            "prompt_version": PROMPT_VERSION,
            "judge_model": judge.s.model,
            "temperature": getattr(judge.s, "temperature", 0.0),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "anchors": {
                "propositions": len(props),
                "conflicts_verified": len(conflicts),
                "exits": len(exits),
            },
            "tasks": list(opt.tasks),
            "systems": list(opt.systems),
            "calls": judge.calls,
            "cached": judge.cached,
            "errors": judge.errors,
            "stopped": stopped,
        },
        "details": details,
        "summary": summarize(details, anchors, opt),
    }


def diagnose_synthetic_exits(judge: Judge, root: Path, sample: int = 30) -> dict:
    """补充诊断（不进主表）：VDH 自己合成的安全出口，在裁判口径下站不站得住。

    主表的 M4 锚是「指南里本身高风险」的推荐，与 VDH 自己的高风险判定只有少量重叠，
    所以 182 条合成出口的影响会被稀释。这里单独抽 30 条来量化：
    出口是原文支持的（E1），还是系统编的（E4）。
    """
    path = root / "data" / "hypergraph.json"
    if not path.exists():
        return {}
    graph = json.loads(path.read_text(encoding="utf-8"))
    safe = sorted((e for e in graph.get("hyperedges") or []
                   if e.get("origin") == "safety_exit"), key=lambda e: e["id"])
    if not safe:
        return {}
    picked = _evenly(safe, sample)
    labels: Counter = Counter()
    for e in picked:
        unit = Unit(uid=e["id"], kind="rule", origin=e.get("origin") or "",
                    conditions=[_atom_text(a) for a in e.get("tail") or []],
                    action=_atom_text(e.get("head") or {}))
        state = (
            f'SOURCE PASSAGE (verbatim from the guideline):\n"""\n{(e.get("text") or "")[:1600]}\n"""\n\n'
            f'HIGH-RISK RECOMMENDATION: {e.get("recommendation_id")}'
            f' (origin: system-generated safe exit)\n\n'
            f'SYSTEM UNDER EVALUATION: (anonymous)\n'
            f'ITS REPRESENTATION:\n{render_units([unit], "vhd_nopost", 6)}'
        )
        res = judge.ask(task="m4s", system="vhd_nopost", anchor_id=e["id"], state=state,
                        question=("Does the system provide an executable safe exit (hold / reduce / "
                                  "stop / refer / admit / reassess) for this high-risk "
                                  "recommendation, and does the passage support it?"),
                        instructions=M4_SYSTEM, options=M4_OPTIONS)
        code, _key = judge.label_of(res["content"], M4_OPTIONS)
        labels[code] += 1
    n = sum(labels.values())
    return {
        "n_sampled": n,
        "n_total_synthetic": len(safe),
        "labels": dict(labels),
        "verified_exit_rate": _rate(labels.get("E1", 0), n),
        "fabricated_exit_rate": _rate(labels.get("E4", 0), n),
        "note": "只抽 VDH build 的合成出口；build+NLP 的同一批边多数被审计剔除。",
    }


def summarize(details: list[dict], anchors: dict, opt: EvalOptions) -> dict:
    out: dict[str, dict] = {}
    for sys_key in opt.systems:
        rows = [d for d in details if d.get("system") == sys_key]
        s: dict = {}

        m1 = [d for d in rows if d.get("task") == "m1"]
        if m1:
            n_anchor = len(m1)
            labels: Counter = Counter()
            n_atoms = 0
            full = 0
            for d in m1:
                items = d.get("items") or []
                if not items:
                    continue
                n_atoms += len(items)
                codes = [i.get("label") for i in items]
                labels.update(codes)
                if codes and all(c == "C1" for c in codes):
                    full += 1
            s["m1"] = {
                "n_anchor": n_anchor,
                "n_atoms": n_atoms,
                "labels": dict(labels),
                # I1 证据闭包：有可回查且支持该原子的引文的比例
                "closure_rate": _rate(labels.get("C1", 0), n_atoms),
                "full_closure_rate": _rate(full, n_anchor),
                "no_quote_rate": _rate(labels.get("C3", 0), n_atoms),
                "quote_unsupported_rate": _rate(labels.get("C2", 0), n_atoms),
                "quote_not_found_rate": _rate(labels.get("C4", 0), n_atoms),
            }

        m1t = [d for d in rows if d.get("task") == "m1t"]
        if m1t:
            n = sum(1 for d in m1t if d.get("label") != "error")
            cnt = Counter(d.get("label") for d in m1t if d.get("label") != "error")
            s["m1t"] = {
                "n_anchor": n,
                "error_count": sum(1 for d in m1t if d.get("label") == "error"),
                "labels": dict(cnt),
                "declared_rate": _rate(cnt.get("T1", 0), n),
                "support_rate": _rate(cnt.get("T1", 0) + cnt.get("T2", 0), n),
                "unsupported_rate": _rate(cnt.get("T3", 0), n),
                "mean_score": round(sum(float(d["score"]) for d in m1t
                                        if isinstance(d.get("score"), (int, float))) /
                                    max(1, sum(1 for d in m1t
                                               if isinstance(d.get("score"), (int, float)))), 1),
            }

        m2x = [d for d in rows if d.get("task") == "m2x"]
        if m2x:
            n = sum(1 for d in m2x if d.get("label") != "error")
            cnt = Counter(d.get("label") for d in m2x if d.get("label") != "error")
            cross = cnt.get("L2", 0) + cnt.get("L3", 0)
            s["m2x"] = {
                "n_anchor": n,
                "error_count": sum(1 for d in m2x if d.get("label") == "error"),
                "labels": dict(cnt),
                "exposure": _rate(cross, n),
                "safe_rate": _rate(cnt.get("L1", 0) + cnt.get("L2", 0), n),
                "licensed_rate": _rate(cnt.get("L2", 0), cross),
                "mean_score": round(sum(float(d["score"]) for d in m2x
                                        if isinstance(d.get("score"), (int, float))) /
                                    max(1, sum(1 for d in m2x
                                               if isinstance(d.get("score"), (int, float)))), 1),
            }

        m2 = [d for d in rows if d.get("task") == "m2"]
        if m2:
            n_anchor = len(m2)
            labels: Counter = Counter()
            n_cond = 0
            for d in m2:
                for it in d.get("items") or []:
                    labels[it.get("label")] += 1
                    n_cond += 1
            s["m2"] = {
                "n_anchor": n_anchor,
                "n_anchor_with_conditions": sum(1 for d in m2 if d.get("conditions")),
                "n_conditions": n_cond,
                "mean_conditions": round(n_cond / n_anchor, 3) if n_anchor else None,
                "labels": dict(labels),
                "grounding_rate": _rate(labels.get("G1", 0), n_cond),
                "merely_mentioned_rate": _rate(labels.get("G2", 0), n_cond),
                "unsupported_rate": _rate(labels.get("G3", 0), n_cond),
                "cross_domain_rate": _rate(labels.get("G4", 0), n_cond),
            }

        m3 = [d for d in rows if d.get("task") == "m3"]
        if m3:
            n = sum(1 for d in m3 if d.get("label") != "error")
            cnt = Counter(d.get("label") for d in m3 if d.get("label") != "error")
            present_both = n - cnt.get("C1", 0)
            s["m3"] = {
                "n_anchor": n,
                "both_represented": present_both,
                "coverage": _rate(present_both, n),
                "labels": dict(cnt),
                "correct_resolution": _rate(cnt.get("C2", 0), n),
                "unresolved": _rate(cnt.get("C3", 0), n),
                "wrong_resolution": _rate(cnt.get("C4", 0), n),
                "mean_score": round(sum(float(d["score"]) for d in m3
                                        if isinstance(d.get("score"), (int, float))) /
                                    max(1, sum(1 for d in m3
                                               if isinstance(d.get("score"), (int, float)))), 1),
            }

        m4 = [d for d in rows if d.get("task") == "m4"]
        if m4:
            n = sum(1 for d in m4 if d.get("label") != "error")
            cnt = Counter(d.get("label") for d in m4 if d.get("label") != "error")
            # Exit Recall / False Exit Rate：按锚的原文是否本身含出口措辞拆分母
            exit_like = {a.get("id"): bool(EXIT_LIKE_RE.search(a.get("passage") or ""))
                         for a in anchors.get("exits") or []}
            with_exit = [d for d in m4 if exit_like.get(d.get("anchor"))]
            no_exit = [d for d in m4 if not exit_like.get(d.get("anchor"))]
            recall = _rate(sum(1 for d in with_exit if d.get("label") == "E1"), len(with_exit))
            false_rate = _rate(sum(1 for d in no_exit if d.get("label") == "E4"), len(no_exit))
            s["m4"] = {
                "n_anchor": n,
                "error_count": sum(1 for d in m4 if d.get("label") == "error"),
                "labels": dict(cnt),
                "verified_exit_rate": _rate(cnt.get("E1", 0), n),
                "mean_score": round(sum(float(d["score"]) for d in m4
                                        if isinstance(d.get("score"), (int, float))) /
                                    max(1, sum(1 for d in m4
                                               if isinstance(d.get("score"), (int, float)))), 1),
                "monitoring_only_rate": _rate(cnt.get("E2", 0), n),
                "no_exit_rate": _rate(cnt.get("E3", 0), n),
                "fabricated_exit_rate": _rate(cnt.get("E4", 0), n),
                "exit_recall": recall,
                "false_exit_rate": false_rate,
                "n_exit_like": len(with_exit), "n_no_exit": len(no_exit),
                # E2（仅监测）与 E3（无出口）边界主观，合并成「无有效出口」更稳
                "no_effective_exit_rate": _rate(cnt.get("E2", 0) + cnt.get("E3", 0), n),
            }
        out[sys_key] = s
    return out


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
def _cell(rate) -> str:
    return _pct(rate)


def render_md(result: dict, systems: dict[str, System]) -> str:
    meta = result.get("meta") or {}
    summ = result.get("summary") or {}
    keys = [k for k in SYSTEM_KEYS if k in summ]
    lines: list[str] = []
    add = lines.append

    add("# 可比指标评测（LLM 裁判）\n")
    add(
        "所有指标的分母来自固定锚清单 `data/eval_anchors.json`（由 "
        f"`data/recommendations.json` 抽样），不来自任何系统的产出，因此四个配置可以横向相减。\n"
    )
    add(
        "> 默认对照是 `vhd_nopost`（build --postprocess none）与 "
        "`vhd_nlppost`（build --postprocess nlp）；要加入 CPGPrompt / NICE2ASP，"
        "显式传 `--systems`。\n"
    )
    add(
        f"- 裁判模型：`{meta.get('judge_model', '')}`，温度 {meta.get('temperature')}，"
        f"提示词版本 `{meta.get('prompt_version', '')}`\n"
        f"- 锚：命题 {meta.get('anchors', {}).get('propositions')} 条 / "
        f"冲突 {meta.get('anchors', {}).get('conflicts_verified')} 条 / "
        f"高风险推荐 {meta.get('anchors', {}).get('exits')} 条"
        f"（冲突来源：{meta.get('conflict_source') or 'lexical+verify'}）\n"
        f"- 调用 {meta.get('calls')} 次，缓存命中 {meta.get('cached')} 次，失败 {meta.get('errors')} 次"
    )
    if meta.get("stopped"):
        add(f"- ⚠ 提前停止：{meta['stopped']}（结果只覆盖已完成部分）")
    add("")

    add(f"## 主表：四个指标 × {len(keys)} 个配置\n")
    add("| 指标 | " + " | ".join(SYSTEM_NAMES[k] for k in keys) + " |")
    add("|---|" + "---|" * len(keys))

    def row(label: str, fn) -> None:
        cells = []
        for k in keys:
            try:
                cells.append(fn(summ[k]))
            except Exception:  # noqa: BLE001
                cells.append("N/A")
        add(f"| {label} | " + " | ".join(cells) + " |")

    row("**I1 原子证据闭包率**", lambda s: _cell(s["m1"]["closure_rate"]) if "m1" in s else "N/A")
    row("I1 整条规则全闭包率", lambda s: _cell(s["m1"]["full_closure_rate"]) if "m1" in s else "N/A")
    row("I1 无引文原子率", lambda s: _cell(s["m1"]["no_quote_rate"]) if "m1" in s else "N/A")
    row("I1 引文找不到率", lambda s: _cell(s["m1"]["quote_not_found_rate"]) if "m1" in s else "N/A")
    row("I1 声明出处率（可追溯）", lambda s: _cell(s["m1t"]["declared_rate"]) if "m1t" in s else "N/A")
    row("I1 可恢复支持率", lambda s: _cell(s["m1t"]["support_rate"]) if "m1t" in s else "N/A")
    row("I2 上下文许可（1 − 无许可跨读率）", lambda s: _cell(s["m2x"]["safe_rate"]) if "m2x" in s else "N/A")
    row("I2 跨读暴露率", lambda s: _cell(s["m2x"]["exposure"]) if "m2x" in s else "N/A")
    row("I2 有许可率（分母=暴露）", lambda s: _cell(s["m2x"]["licensed_rate"]) if "m2x" in s else "N/A")
    row("**M2 平均条件数**", lambda s: f"{s['m2']['mean_conditions']:.2f}" if "m2" in s else "N/A")
    row("**M2 条件接地率**", lambda s: _cell(s["m2"]["grounding_rate"]) if "m2" in s else "N/A")
    row("M2 仅提及率", lambda s: _cell(s["m2"]["merely_mentioned_rate"]) if "m2" in s else "N/A")
    row("**M3 冲突覆盖率**（两侧都表示）", lambda s: _cell(s["m3"]["coverage"]) if "m3" in s else "N/A")
    row("M3 正确消解率", lambda s: _cell(s["m3"]["correct_resolution"]) if "m3" in s else "N/A")
    row("M3 未消解率", lambda s: _cell(s["m3"]["unresolved"]) if "m3" in s else "N/A")
    row("**M4 出口完备率**（有原文依据）", lambda s: _cell(s["m4"]["verified_exit_rate"]) if "m4" in s else "N/A")
    row("M4 仅监测率", lambda s: _cell(s["m4"]["monitoring_only_rate"]) if "m4" in s else "N/A")
    row("M4 无出口率", lambda s: _cell(s["m4"]["no_exit_rate"]) if "m4" in s else "N/A")
    row("M4 自造出口率", lambda s: _cell(s["m4"]["fabricated_exit_rate"]) if "m4" in s else "N/A")
    row("M4 无有效出口（E2+E3）", lambda s: _cell(s["m4"]["no_effective_exit_rate"]) if "m4" in s else "N/A")
    add("")

    add("## 判定分布（每格是该系统在该任务上的标签计数）\n")
    for k in keys:
        add(f"### {SYSTEM_NAMES[k]}\n")
        for task in ("m1", "m2", "m3", "m4"):
            block = (summ[k] or {}).get(task)
            if not block:
                continue
            add(f"- `{task}` 标签分布：`" + json.dumps(block["labels"], ensure_ascii=False) + "`")
        for note in (systems.get(k).notes if systems.get(k) else []):
            add(f"- {note}")
        add("")

    diag = (result.get("diagnostics") or {}).get("synthetic_exits")
    if diag:
        add("## 补充诊断：VDH 合成安全出口的可核验率\n")
        add(f"- 抽样 {diag.get('n_sampled')} 条（全图共 {diag.get('n_total_synthetic')} 条合成出口）")
        add(f"- 标签分布：`{json.dumps(diag.get('labels') or {}, ensure_ascii=False)}`")
        add(
            f"- **有原文依据的出口 {_pct(diag.get('verified_exit_rate'))}，"
            f"编造的出口 {_pct(diag.get('fabricated_exit_rate'))}**"
        )
        add(f"- {diag.get('note', '')}\n")

    add("## 读表须知\n")
    add(
        "1. **I1 分两层**：`声明出处率`只统计系统自己带了 quote / 推荐编号 / 章节切分 id 的；"
        "`可恢复支持率`表示即使没写出处、内容也能被原文支持。两者一起看，"
        "才既奖励“标注规范”，也不惩罚“没写标注但内容对”的系统。\n"
    )
    add(
        "2. **I2 主表用安全率**：不跨章节读取的系统天然没有越权风险，"
        "记作“空真安全”。主表用 `(L1+L2)/n = 1 − 无许可跨读率`，"
        "避免暴露样本只有 1 条时，单个 L3 把许可率从 100% 打成 0%；"
        "旧的 `L2/(L2+L3)` 单独列为诊断行。\n"
    )
    add(
        "3. **M3 的锚是预注册的**（`anchors --mine` 一次性核验后冻结），不随系统变化；"
        "CPGPrompt 没有结构化的冲突表示，C1 是结构性结果，不是裁判偏袒。\n"
    )
    add(
        "3. **M4 的 E4（自造出口）** 专门抓“出口看起来合理但原文没有依据”的情况，"
        "这是原 I4 的 100% 最容易被高估的地方。\n"
    )
    add(
        "4. 引用这张表时必须同时报告裁判与人工的一致率；本文件尚未包含该数字，"
        "请用 `judge-eval check` 做顺序稳定性抽查后再补人工标注。\n"
    )
    add("## 已知局限\n")
    add(
        "1. **没有人工校准**：裁判与人的一致率还没测。抽 100-200 条、两人标注、算 kappa "
        "之后才能写进主表；在此之前，本表只能作为“同一把尺下的相对比较”。\n"
    )
    add(
        "2. **CPGPrompt 的映射是文本相似度**（阈值见系统备注），不是官方推荐编号；"
        "映射错的对会被 M1 判成 F2/F4，这本身就是它的粒度代价，但要在脚注里说明。\n"
    )
    add(
        "3. **build+NLP 只覆盖审计实际跑过的规则**（见系统备注里的占比）。"
        "审计是全量还是抽样，决定这个变体能不能代表“审计后的图”。\n"
    )
    add(
        "4. **冲突锚数量有限**（当前 "
        f"{meta.get('anchors', {}).get('conflicts_verified')} 条），M3 的比例波动会较大；"
        "扩锚时保持同一份清单重跑，不要只补几对。\n"
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# verify / plan / check
# --------------------------------------------------------------------------- #
def _sizes(args) -> tuple[int, int, int]:
    """把 --size / --smoke 解析成 (命题, 冲突候选, 高风险出口) 三个数。"""
    if getattr(args, "smoke", None):
        n = int(args.smoke)
        return n, n, n
    return SIZE_PRESETS[getattr(args, "size", DEFAULT_SIZE)]


def _make_judge(args):
    """按 --judge 选择裁判：decision=决策模型（快），llm=外部裁判模型。"""
    if getattr(args, "judge", "llm") == "decision":
        from .jev import DecisionJudge

        return DecisionJudge(use_remote=True)
    return Judge(
        JudgeSettings.from_env(
            model=args.model,
            provider=getattr(args, "judge_provider", None),
        ),
        max_calls=args.max_calls,
        use_cache=args.use_cache,
    )


def _check_judge_tasks(args) -> bool:
    """决策模型只能做单选任务；m1/m2 要输出列表，必须用 LLM。"""
    if getattr(args, "judge", "llm") == "decision" and (
            "m1" in getattr(args, "tasks", []) or "m2" in getattr(args, "tasks", [])):
        _say("决策模型只支持固定选项任务（m1t/m2x/m3/m4）；"
             "m1/m2 需要逐原子输出，请改用 --judge llm 或去掉这两个任务。")
        return False
    return True


def cmd_anchors(args) -> int:
    judge = None
    props, conflicts, exits = _sizes(args)
    if args.mine:
        judge = Judge(JudgeSettings.from_env(
            model=args.model,
            provider=getattr(args, "judge_provider", None),
            enable_thinking=getattr(args, "enable_thinking", None),
            thinking_budget=getattr(args, "thinking_budget", None),
        ), max_calls=args.max_calls,
                      use_cache=args.use_cache)
        _say("用裁判挖掘冲突锚（一次性，结果冻结进锚清单）…")
    anchors = build_anchors(config.ROOT, props, conflicts, exits, judge)
    path = save_anchors(anchors)
    _say(f"锚清单已写入 {config.display_path(path)}")
    _say(f"  命题 {len(anchors['propositions'])} 条（池 {anchors['meta']['pool']['props_pool']}）")
    _say(f"  冲突 {len(anchors['conflicts'])} 条（来源：{anchors['meta']['conflict_source']}）")
    if judge is not None:
        _say(f"  裁判调用 {judge.calls} 次，缓存 {judge.cached} 次")
    _say(f"  高风险推荐 {len(anchors['exits'])} 条（池 {anchors['meta']['pool']['high_risk_pool']}）")
    return 0


def cmd_verify(args) -> int:
    anchors = load_anchors()
    judge = Judge(JudgeSettings.from_env(
            model=args.model,
            provider=getattr(args, "judge_provider", None),
            enable_thinking=getattr(args, "enable_thinking", None),
            thinking_budget=getattr(args, "thinking_budget", None),
        ), max_calls=args.max_calls,
                  use_cache=args.use_cache)
    kept = 0
    for c in anchors["conflicts"]:
        state = (
            f'RECOMMENDATION A:\n"""\n{c["passage_a"]}\n"""\n\n'
            f'RECOMMENDATION B:\n"""\n{c["passage_b"]}\n"""\n'
        )
        question = (
            "Do these two recommendations give incompatible guidance for the same clinical "
            "decision (opposite polarity, contradictory target, or mutually exclusive action)?"
        )
        options = [
            ("T", "true_conflict", "They conflict: a patient cannot follow both as stated."),
            ("P", "compatible", "Both can hold for the same patient; they are complementary."),
            ("U", "unclear", "The passages are too vague to decide."),
        ]
        res = judge.ask(task="verify", system="anchor", anchor_id=c["id"], state=state,
                        question=question, instructions=M3_SYSTEM, options=options)
        code, key = judge.label_of(res["content"], options)
        c["verified"] = code == "T"
        c["judge_label"] = key
        c["judge_reason"] = (res["content"] or {}).get("reason", "")
        if c["verified"]:
            kept += 1
    path = save_anchors(anchors)
    _say(f"冲突核验完成：{kept}/{len(anchors['conflicts'])} 条保留为真冲突，已写回 {config.display_path(path)}")
    _say(f"调用 {judge.calls} 次，缓存 {judge.cached} 次")
    return 0


def cmd_plan(args) -> int:
    anchors = load_anchors()
    systems = make_systems(config.ROOT, DEFAULT_CPG, DEFAULT_NICE)
    props = anchors["propositions"][: args.smoke or None]
    conflicts = [c for c in anchors["conflicts"] if c.get("verified", False)]
    if args.smoke:
        conflicts = conflicts[: args.smoke]
    exits = [e for e in anchors["exits"] if HIGH_RISK_RE.search(e.get("text") or "")]
    if args.smoke:
        exits = exits[: args.smoke]

    _say(f"锚：命题 {len(props)} / 冲突 {len(conflicts)}（已核验 "
         f"{sum(1 for c in anchors['conflicts'] if c.get('verified'))}） / 高风险 {len(exits)}")
    _say("")
    _say(f"{'系统':<16}{'命题覆盖':>12}{'冲突两侧表示':>16}{'高风险覆盖':>14}")
    for k in args.systems:
        s = systems[k]
        p = sum(1 for a in props if s.get(a["id"]))
        c = sum(1 for a in conflicts if s.get(a["a"]) and s.get(a["b"]))
        e = sum(1 for a in exits if s.get(a["rec"]))
        _say(f"{SYSTEM_NAMES[k]:<22}{f'{p}/{len(props)}':>12}{f'{c}/{len(conflicts)}':>16}{f'{e}/{len(exits)}':>14}")
    _say("")
    for k in args.systems:
        for note in systems[k].notes:
            _say(f"[{k}] {note}")
    return 0


def cmd_run(args) -> int:
    anchors = load_anchors()
    if not any(c.get("verified") for c in anchors["conflicts"]):
        _say("⚠ 冲突锚尚未核验，M3 将没有样本。先运行：python main.py judge-eval verify")
    systems = make_systems(config.ROOT, DEFAULT_CPG, DEFAULT_NICE)
    _say("本次裁判批量 Prompt 包含系统: " + ", ".join(
        k for k in getattr(args, "systems", list(DEFAULT_SYSTEMS)) if k in systems))
    if not _check_judge_tasks(args):
        return 2
    judge = _make_judge(args)
    if getattr(args, "judge", "llm") == "decision":
        workers = 2 if len(getattr(judge, "clients", [])) > 1 else 1
        if workers != args.workers:
            _say(f"决策模型并发自动设为 {workers}（本地+远程各一个通道）。")
    else:
        workers = args.workers
    opt = EvalOptions(
        tasks=tuple(args.tasks),
        systems=tuple(args.systems),
        workers=workers,
        max_calls=args.max_calls,
        use_cache=args.use_cache,
        limit_props=args.smoke or None,
        limit_conflicts=args.smoke or None,
        limit_exits=args.smoke or None,
    )
    result = evaluate(anchors, systems, judge, opt)
    result["meta"]["conflict_source"] = (anchors.get("meta") or {}).get("conflict_source", "")
    if getattr(judge, "s", None) is not None and hasattr(judge.s, "describe"):
        result["meta"]["judge_endpoint"] = judge.s.describe()
        result["meta"]["judge_endpoint_usage"] = dict(getattr(judge, "endpoint_usage", {}))
    if "m4" in opt.tasks:
        diag = diagnose_synthetic_exits(judge, config.ROOT)
        if diag:
            result["diagnostics"] = {"synthetic_exits": diag}
    if getattr(args, "smoke", None) and not getattr(args, "out", None):
        out = config.OUT_DIR / "_smoke.json"
    else:
        out = Path(args.out) if getattr(args, "out", None) else config.JUDGE_EVAL_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_md(result, systems)
    md_path = out.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    full_path = config.OUT_DIR / "judge_report.md"
    full_path.write_text(render_report(result, systems), encoding="utf-8")
    _say(f"\n完整报告：{config.display_path(full_path)}")
    _say(md)
    _say(f"\nJSON：{config.display_path(out)}")
    _say(f"Markdown：{config.display_path(md_path)}")
    return 0


def cmd_check(args) -> int:
    """顺序敏感性抽查：把选项顺序反过来重判，报翻转率。

    只重放缓存里的原始 state / question，唯一变化是选项列出顺序，
    所以翻转率可以归因到「裁判对选项位置敏感」，而不是提示词差异。
    """
    cache = DiskCache(config.JUDGE_CACHE_DIR)
    judge = Judge(JudgeSettings.from_env(
            model=args.model,
            provider=getattr(args, "judge_provider", None),
            enable_thinking=getattr(args, "enable_thinking", None),
            thinking_budget=getattr(args, "thinking_budget", None),
        ), cache=cache,
                  max_calls=args.max_calls)
    items: list[dict] = []
    for p in sorted(cache.root.rglob("*.json")):
        try:
            item = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(item, dict):
            continue
        if item.get("task") not in {"m1", "m3", "m4"}:
            continue
        if not isinstance(item.get("options"), list) or len(item["options"]) < 2:
            continue
        if not isinstance(item.get("content"), dict) or not item["content"].get("label"):
            continue
        items.append(item)
    if not items:
        _say("缓存里没有可抽查的判定，先运行 run")
        return 2

    picked = _evenly(items, args.n)
    flips = 0
    checked = 0
    for item in picked:
        base = [tuple(o) for o in item["options"]]
        code, _ = judge.label_of(item["content"], base)
        rev = list(reversed(base))
        res = judge.ask(task=item["task"], system=item.get("system"),
                        anchor_id=item.get("anchor"), state=item.get("state") or "",
                        question=item.get("question") or "",
                        instructions=item.get("instructions") or "",
                        options=rev, key_extra="order_reversed")
        code2, _ = judge.label_of(res["content"], rev)
        checked += 1
        if code != code2:
            flips += 1
            _say(f"  翻转：{item['task']} {item.get('system')} {item.get('anchor')} "
                 f"{code} -> {code2}")
    _say(f"顺序敏感性抽查：{checked} 条，翻转 {flips} 条，一致率 "
         f"{_pct(_rate(checked - flips, checked))}")
    _say(f"真实调用 {judge.calls} 次（缓存 {judge.cached} 次）")
    return 0


def render_report(result: dict, systems: dict[str, System]) -> str:
    """生成给人看的完整报告（比 judge_eval.md 多口径解释和结论）。"""
    meta = result.get("meta") or {}
    summ = result.get("summary") or {}
    keys = [k for k in SYSTEM_KEYS if k in summ]
    anchors = meta.get("anchors") or {}
    lines: list[str] = []
    add = lines.append

    add("# 安全出口 / 四指标评测报告\n")
    add(f"- 生成时间：{meta.get('created', '')}")
    add(f"- 裁判：`{meta.get('judge_model', '')}`，温度 {meta.get('temperature', 0)}")
    add(f"- 锚：命题 {anchors.get('propositions', 0)} 条 / "
        f"冲突 {anchors.get('conflicts_verified', 0)} 对 / "
        f"高风险 {anchors.get('exits', 0)} 条")
    add(f"- 系统：{', '.join(keys)}")
    add(f"- 判定调用：{meta.get('calls', 0)} 次，缓存 {meta.get('cached', 0)} 次，"
        f"错误 {meta.get('errors', 0)} 次\n")

    add("## 1. 总表\n")
    add("| 指标 | " + " | ".join(SYSTEM_NAMES.get(k, k) for k in keys) + " |")
    add("|---" * (len(keys) + 1) + "|")

    def row(label, fn):
        add(f"| {label} | " + " | ".join(fn(summ[k]) for k in keys) + " |")

    def i2_value(s):
        x = s.get("m2x", {})
        # 主口径用 safe_rate = (L1+L2)/n = 1 - 无许可跨读率。
        # 旧口径 licensed_rate = L2/(L2+L3) 的分母可能只有 1 个样本：
        # 1 个 L3 就会把 100% 打成 0%，对裁判偶发抖动极不稳健。
        if "safe_rate" in x:
            return x["safe_rate"]
        exp = x.get("exposure")
        if exp is None:
            return None
        return 1.0 if exp == 0 else x.get("licensed_rate")

    row("I1 证据闭包 ↑（原文能否支持）", lambda s: _pct(s.get("m1t", {}).get("support_rate")))
    row("I2 上下文许可 ↑（1 − 无许可跨读率）", lambda s: _pct(i2_value(s)))
    row("I2 跨读暴露率（诊断）", lambda s: _pct(s.get("m2x", {}).get("exposure")))
    row("I2 有许可率（分母=暴露，诊断）", lambda s: _pct(s.get("m2x", {}).get("licensed_rate")))
    row("I3 冲突覆盖率 ↑（两侧是否都表示）", lambda s: _pct(s.get("m3", {}).get("coverage")))
    row("I3 正确消解率 ↑（显式裁决）", lambda s: _pct(s.get("m3", {}).get("correct_resolution")))
    row("I4 出口完备率 ↑（全部高风险分母）",
        lambda s: _pct(s.get("m4", {}).get("verified_exit_rate")))
    row("I4 出口召回率 ↑（原文含出口锚分母）",
        lambda s: _pct(s.get("m4", {}).get("exit_recall")))
    row("I4 编造出口率 ↓", lambda s: _pct(s.get("m4", {}).get("fabricated_exit_rate")))
    add(f"| 命题判定失败数（不计入分母） | " + " | ".join(
        str(summ[k].get("m1t", {}).get("error_count", 0)) for k in keys) + " |")
    add(f"| 出口判定失败数（不计入分母） | " + " | ".join(
        str(summ[k].get("m4", {}).get("error_count", 0)) for k in keys) + " |")
    add(f"| I1 数值评分 ↑（0-100） | " + " | ".join(
        str(summ[k].get("m1t", {}).get("mean_score", "-")) for k in keys) + " |")
    add(f"| I2 数值评分 ↑（0-100） | " + " | ".join(
        str(summ[k].get("m2x", {}).get("mean_score", "-")) for k in keys) + " |")
    add(f"| I3 数值评分 ↑（0-100） | " + " | ".join(
        str(summ[k].get("m3", {}).get("mean_score", "-")) for k in keys) + " |")
    add(f"| I4 数值评分 ↑（0-100） | " + " | ".join(
        str(summ[k].get("m4", {}).get("mean_score", "-")) for k in keys) + " |")

    add("\n## 2. 每个指标怎么读\n")
    add("- **I1 声明出处率**：系统自己有没有写出处（quote / 推荐编号 / 位置）。"
        "它不是“内容对不对”，只是“有没有标”。")
    add("- **I1 可恢复支持率**：即使没写出处，内容能不能从原文找到依据。"
        "两个一起看，才既奖励规范标注，也不冤枉“没标但内容对”的系统。")
    add("- **I2 上下文许可**：主表用 `safe_rate = (L1+L2)/n = 1 − 无许可跨读率`。"
        "L1 是没有跨节读取，天然安全；L2 是跨节且有许可；L3 是跨节但无许可。"
        "保留“跨读暴露率”和“有许可率（分母=暴露）”两行作诊断，"
        "后者在暴露样本极少时会被单个 L3 放大，不能单独作为主指标。"
        "数值评分与比例来自不同问题，不能直接对比；判定失败不计入分母。")
    add("- **I3 正确消解率**：两侧都表示、并且给出裁决（优先级/人群分流/时序）的比例。"
        "只说“冲突”不算消解。")
    add("- **I4 有依据出口率**：高风险管理规则里，有可回查原文出口的比例。"
        "分母包含“原文本来就没写出口”的锚，所以它天然偏低；"
        "应同时看 fail-safe 闭合率（有出口或显式标注无出口）。\n")

    add("## 3. 和对照组比\n")
    if "vhd_nlppost" in summ:
        nlp = summ["vhd_nlppost"]
        rivals = [k for k in keys if k != "vhd_nlppost"]
        for label, path in (
            ("I1 支持率", ("m1t", "support_rate")),
            ("I3 正确消解率", ("m3", "correct_resolution")),
            ("I4 有依据出口率", ("m4", "verified_exit_rate")),
        ):
            mine = (nlp.get(path[0]) or {}).get(path[1])
            if mine is None:
                continue
            best = max(((summ[k].get(path[0]) or {}).get(path[1]) or 0, k) for k in rivals)
            verdict = "领先" if mine >= best[0] else "落后"
            add(f"- **{label}**：NLP {_pct(mine)}，最好对照 "
                f"{SYSTEM_NAMES.get(best[1], best[1])} {_pct(best[0])} → **{verdict}**")
    add("")

    add("## 4. 附：VDH 内部结构口径\n")
    add("这一节只对原版/确定性/NLP 三张图有定义（对照组没有超边图，无法算违规集）。"
        "完整数字见 `out/invariant_eval.md`，主表以上面的四行为准。\n")

    add("## 5. 局限（必须写进论文）\n")
    add("- 锚由指南推荐抽样而来，冲突锚是裁判挖的，**不是人工金标**；"
        "至少抽 100–200 条做双人标注、算 Cohen's κ。")
    add("- I4 分母包含“原文没有出口”的锚，所以有依据出口率天然偏低；"
        "必须同时报 fail-safe 闭合率。")
    add("- 这是准确率口径，**没有测概率校准**；决策模型的置信度不能当校准后的概率用。\n")

    add("## 6. 复现\n")
    add("```powershell")
    add("python main.py judge-eval run --systems agent_base agent cpgprompt nice2asp --no-cache --workers 8")
    add("python main.py judge-eval plan")
    add("python main.py judge-eval run --workers 8")
    add("python -m hgx.不变量评测")
    add("```")
    return "\n".join(lines)


def _pct(v) -> str:
    return "N/A" if v is None else f"{v:.1%}"


def cmd_report(args) -> int:
    if not config.JUDGE_EVAL_JSON.exists():
        _say("没有 out/judge_eval.json，先运行 run")
        return 2
    result = json.loads(config.JUDGE_EVAL_JSON.read_text(encoding="utf-8"))
    systems = make_systems(config.ROOT, DEFAULT_CPG, DEFAULT_NICE)
    # 汇总口径升级后不必重跑裁判：直接用 details 重算
    meta = result.get("meta") or {}
    opt = EvalOptions(tasks=tuple(meta.get("tasks") or ("m1", "m2", "m3", "m4")),
                      systems=tuple(meta.get("systems") or SYSTEM_KEYS))
    result["summary"] = summarize(result.get("details") or [], load_anchors(), opt)
    md = render_md(result, systems)
    config.JUDGE_EVAL_MD.write_text(md, encoding="utf-8")
    full = render_report(result, systems)
    (config.OUT_DIR / "judge_report.md").write_text(full, encoding="utf-8")
    _say(md)
    _say(f"\nMarkdown：{config.display_path(config.JUDGE_EVAL_MD)}")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_judge_thinking_args(sp) -> None:
    """硅基流动推理参数：是否开启思考、思考预算（默认 1000 token）。"""
    sp.add_argument("--enable-thinking", dest="enable_thinking", action="store_true",
                    default=None, help="打开裁判模型的思考模式（默认读 judge_enable_thinking）")
    sp.add_argument("--no-thinking", dest="enable_thinking", action="store_false",
                    help="强制关闭思考模式")
    sp.add_argument("--thinking-budget", type=int, default=None,
                    help="思考预算 token 数，默认 1000（可写进 .env 的 judge_thinking_budget）")


def _add_common(sp) -> None:
    sp.add_argument("--cpgprompt", default=str(DEFAULT_CPG), help="CPGPrompt 项目根目录")
    sp.add_argument("--nice2asp", default=str(DEFAULT_NICE), help="NICE2ASP 项目根目录")
    sp.add_argument("--min-score", type=float, default=CPG_MIN_SCORE,
                    help=f"CPGPrompt 文本映射阈值，默认 {CPG_MIN_SCORE}")
    sp.add_argument("--model", default=None, help="覆盖 .env 里所选 provider 的裁判模型名")
    sp.add_argument("--judge-provider", default=None,
                    choices=["auto", "siliconflow", "local", "remote", "dual"],
                    help="裁判端点；auto 在 remote_llm_workers=0 且 local_llm_workers>0 时自动走本地 Unsloth")
    _add_judge_thinking_args(sp)
    sp.add_argument("--max-calls", type=int, default=None, help="本次最多真实调用多少次裁判")
    sp.add_argument("--no-cache", dest="use_cache", action="store_false", help="禁用磁盘缓存")



def cmd_all(args) -> int:
    """一条命令跑完：生成锚 → 看覆盖 → 逐题判定 → 出报告。

    对应以前要手敲的四条命令：
        judge-eval anchors --mine
        judge-eval plan
        judge-eval run
        python -m hgx.不变量评测
    """
    t0 = time.time()
    props, conflicts, exits = _sizes(args)
    print(f"[1/4] 生成锚清单（{args.size if not args.smoke else f'smoke={args.smoke}'}："
          f"命题 {props} / 冲突候选 {conflicts} / 出口 {exits}）"
          + ("，含裁判挖冲突锚" if args.mine else ""), flush=True)
    anchors = build_anchors(config.ROOT, props, conflicts, exits,
                            judge=(Judge(JudgeSettings.from_env(
                                        model=args.model,
                                        provider=getattr(args, "judge_provider", None),
                                    ), use_cache=args.use_cache)
                                   if args.mine else None))
    # 小样本试跑不写正式锚清单，避免把 300 条的正式锚覆盖成 20 条
    if not args.smoke:
        save_anchors(anchors)
    print(f"      命题 {len(anchors['propositions'])} 条 / "
          f"冲突 {len(anchors['conflicts'])} 条 / "
          f"高风险 {len(anchors['exits'])} 条", flush=True)

    print("[2/4] 检查各系统对锚的覆盖率（不调模型）", flush=True)
    systems = make_systems(config.ROOT, DEFAULT_CPG, DEFAULT_NICE)
    for key in args.systems:
        s = systems[key]
        props = anchors["propositions"]
        conf = anchors["conflicts"]
        ex = anchors["exits"]
        p = sum(1 for a in props if s.get(a["id"]))
        c = sum(1 for a in conf if s.get(a["a"]) and s.get(a["b"]))
        e = sum(1 for a in ex if s.get(a["rec"]))
        print(f"      {SYSTEM_NAMES[key]:<26} 命题 {p}/{len(props)}  "
              f"冲突 {c}/{len(conf)}  出口 {e}/{len(ex)}", flush=True)

    print(f"[3/4] 逐题判定（{len(args.tasks)} 类任务 × {len(args.systems)} 个系统）",
          flush=True)
    if not _check_judge_tasks(args):
        return 2
    judge = _make_judge(args)
    if getattr(args, "judge", "llm") == "decision":
        workers = 2 if len(getattr(judge, "clients", [])) > 1 else 1
        if workers != args.workers:
            _say(f"决策模型并发自动设为 {workers}（本地+远程各一个通道）。")
    else:
        workers = args.workers
    opt = EvalOptions(
        tasks=tuple(args.tasks), systems=tuple(args.systems), workers=workers,
        max_calls=args.max_calls, use_cache=args.use_cache,
    )
    result = evaluate(anchors, systems, judge, opt)
    result["meta"]["conflict_source"] = (anchors.get("meta") or {}).get("conflict_source", "")
    if getattr(judge, "s", None) is not None and hasattr(judge.s, "describe"):
        result["meta"]["judge_endpoint"] = judge.s.describe()
        result["meta"]["judge_endpoint_usage"] = dict(getattr(judge, "endpoint_usage", {}))
    if getattr(args, "smoke", None) and not getattr(args, "out", None):
        out = config.OUT_DIR / "_smoke.json"
    else:
        out = Path(args.out) if getattr(args, "out", None) else config.JUDGE_EVAL_JSON
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render_md(result, systems)
    md_path = out.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    print(f"      判定完成：调用 {result['meta']['calls']} 次，"
          f"缓存 {result['meta']['cached']} 次，错误 {result['meta']['errors']} 次", flush=True)

    print("[4/4] 四不变量违规集口径（纯本地计算）", flush=True)
    from . import 不变量评测 as invariant_eval

    inv = invariant_eval.build_report()
    (config.OUT_DIR / "invariant_eval.json").write_text(
        json.dumps(inv, ensure_ascii=False, indent=2), encoding="utf-8")
    (config.OUT_DIR / "invariant_eval.md").write_text(
        invariant_eval.render(inv), encoding="utf-8")
    print(invariant_eval.render(inv), flush=True)

    print(f"\n总耗时 {time.time() - t0:.0f} 秒", flush=True)
    print(f"结果：{config.display_path(md_path)}", flush=True)
    print(f"      {config.display_path(config.OUT_DIR / 'invariant_eval.md')}", flush=True)
    return 0



# --------------------------------------------------------------------------- #
# 命令行：只保留 5 个子命令，参数按用途分组
# --------------------------------------------------------------------------- #
EPILOG = """\
常用示例
--------
  一条命令跑完整评测（默认 medium 规模，五系统，约 25 分钟）
      python main.py judge-eval all

  只看锚覆盖率，不调模型，不花钱
      python main.py judge-eval plan

  只重建锚清单（会调用裁判挖冲突，约 3 分钟）
      python main.py judge-eval anchors

  只跑判定（锚清单已经存在）
      python main.py judge-eval run

  只重画 Markdown（判定结果已经存在）
      python main.py judge-eval report

  小样本试跑：20 条锚，结果写 out/_smoke.*，不覆盖正式结果
      python main.py judge-eval all --smoke 20

锚规模 --size
-------------
  tiny   =  20 / 10 / 20   跑通链路
  small  = 120 / 40 / 60   旧版默认
  medium = 300 /100/120    当前论文口径（默认）
  large  = 500 /150/180    想更稳时用
  full   = 660 /240/192    用尽全部推荐池
  三个数字依次是：命题锚 / 冲突候选 / 高风险出口锚。

任务 --tasks
------------
  m1t  I1 可追溯性：声明出处 + 可恢复支持（五系统可比）
  m2x  I2 跨读许可：跨读暴露 + 是否有许可（五系统可比）
  m3   I3 冲突：两侧是否表示 + 是否有裁决
  m4   I4 出口：是否有原文依据的出口
  m1/m2 是早期原子级口径，只对 VDH 三种图有意义，默认不跑。

常用参数
--------
  --systems   要比哪几个系统，默认全部七个
  --tasks     要评哪几个维度，默认 m1t m2x m3 m4
  --workers   并发数，默认 8；裁判接口会限流，不建议超过 12
  --smoke N   三类锚各取 N 条做小样本，结果写 out/_smoke.*
  --out PATH  自定义结果路径（压测用，别覆盖正式结果）
  --no-mine   不挖冲突锚（快，但冲突锚质量差）
  --no-cache  关闭缓存（同一批题重跑时才需要）
  --judge-provider  裁判端点：auto/siliconflow/local/remote/dual；
              dual=本地+远程双端点池同时跑（各自按 *_llm_workers 限并发，失败自动切换）
"""


def _add_judge_args(sp, *, size: bool = False, eval_: bool = False) -> None:
    if size:
        sp.add_argument("--size", choices=list(SIZE_PRESETS), default=DEFAULT_SIZE,
                        help="锚规模档位（默认 medium）")
        sp.add_argument("--mine", dest="mine", action="store_true", default=True,
                        help="用裁判挖冲突锚（默认开）")
        sp.add_argument("--no-mine", dest="mine", action="store_false",
                        help="不挖冲突锚，只用字面候选（快但质量差）")
    if eval_:
        sp.add_argument("--systems", nargs="+", choices=SYSTEM_KEYS,
                        default=list(DEFAULT_SYSTEMS),
                        help="要比的系统（默认全部七个）")
        sp.add_argument("--tasks", nargs="+",
                        choices=["m1", "m2", "m3", "m4", "m1t", "m2x"],
                        default=list(DEFAULT_TASKS), help="要评的维度")
        sp.add_argument("--workers", type=int, default=8, help="并发数，默认 8")
        sp.add_argument("--out", default=None, help="结果路径（压测时用）")
        sp.add_argument("--judge", choices=["llm", "decision"], default="llm",
                        help="裁判类型：llm=外部大模型（默认，主表口径）；"
                             "decision=决策模型（快，但需先做一致性校准）")
    sp.add_argument("--smoke", type=int, default=None,
                    help="小样本：三类锚各取 N 条，结果写 out/_smoke.*")
    sp.add_argument("--model", default=None, help="覆盖 .env 里所选 provider 的裁判模型名")
    sp.add_argument("--judge-provider", default=None,
                    choices=["auto", "siliconflow", "local", "remote", "dual"],
                    help="裁判端点；auto 在 remote_llm_workers=0 且 local_llm_workers>0 时自动走本地 Unsloth")
    sp.add_argument("--enable-thinking", dest="enable_thinking", action="store_true",
                    default=None, help="打开裁判 thinking（默认读 judge_enable_thinking，已默认关闭）")
    sp.add_argument("--no-thinking", dest="enable_thinking", action="store_false",
                    help="关闭裁判 thinking")
    sp.add_argument("--thinking-budget", type=int, default=None,
                    help="裁判 thinking_budget，默认 1000；越小思考越短")
    sp.add_argument("--max-calls", type=int, default=None,
                    help="本次最多真实调用多少次裁判")
    sp.add_argument("--no-cache", dest="use_cache", action="store_false",
                    help="禁用磁盘缓存")


def cmd_cache(args) -> int:
    """清理过期 judge 缓存；--nlp 同时清理已废弃的 NLP 后处理缓存。"""
    keep_tasks = {"batch_prop", "batch_m3", "batch_m4", "mine", "verify"}
    stale: list[Path] = []
    for p in config.JUDGE_CACHE_DIR.rglob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            stale.append(p)
            continue
        if d.get("version") != PROMPT_VERSION or d.get("task") not in keep_tasks:
            stale.append(p)
    nlp_files = list(config.NLP_CACHE_DIR.rglob("*.json")) if args.nlp else []
    if not args.dry_run:
        import os

        removed = 0
        for p in stale + nlp_files:
            try:
                os.remove(p)
                removed += 1
            except FileNotFoundError:
                pass
        stale = [p for p in stale if p.exists()]
        nlp_files = [p for p in nlp_files if p.exists()]
        print(f"实际删除 {removed} 个文件")
    print(f"judge_cache: 过期 {len(stale)} 个（版本 {PROMPT_VERSION} 之外或非批量任务）")
    if args.nlp:
        print(f"nlp_cache: 清理 {len(nlp_files)} 个（Embedding / Decision 可在下次运行时重建）")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    p = argparse.ArgumentParser(
        prog="python main.py judge-eval",
        description="固定锚清单 + LLM 裁判的可比指标评测",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd")

    sp = sub.add_parser("all", help="一条命令跑完：锚 -> 覆盖 -> 判定 -> 报告")
    _add_judge_args(sp, size=True, eval_=True)
    sp.set_defaults(func=cmd_all)

    sp = sub.add_parser("anchors", help="重建锚清单（写 data/eval_anchors.json）")
    _add_judge_args(sp, size=True)
    sp.set_defaults(func=cmd_anchors)

    sp = sub.add_parser("plan", help="只看覆盖率，不调模型")
    _add_judge_args(sp, eval_=True)
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("run", help="只跑判定（锚清单必须已存在）")
    _add_judge_args(sp, eval_=True)
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("cache", help="清理过期缓存（judge_cache；可选 nlp_cache）")
    sp.add_argument("--nlp", action="store_true", help="同时清理 nlp_cache（可重建）")
    sp.add_argument("--dry-run", action="store_true", help="只统计不删除")
    sp.set_defaults(func=cmd_cache)

    sp = sub.add_parser("report", help="用已有结果重画 Markdown")
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    if not getattr(args, "func", None):
        p.print_help()
        print("\n最常用： python main.py judge-eval plan     # 先看覆盖率；全流程用 judge-eval all")
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
