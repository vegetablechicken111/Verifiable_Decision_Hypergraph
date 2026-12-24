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
    python main.py judge-eval anchors      # 重建固定锚清单（默认挖+盲核验冲突；写盘前自动备份旧锚）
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
import shutil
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
# 宽松「出口类」措辞：只用于给 M4 的高风险锚做抽样分层，绝不直接用作 exit_recall 分母。
# 原因：它包含 monitor/reduc，会命中 "monitoring device" 和 "reduce the risk of stroke"。
EXIT_LIKE_RE = re.compile(
    r"(hold|reduc\w*|discontinu\w*|stop|withhold|refer\w*|admit|reassess|re-evaluat\w*|"
    r"monitor\w*|consult\w*)",
    re.I,
)
# 严格「原文确实给出出口/禁忌处置」判定：只用于 exit_recall 分母，对所有系统一致。
# 显式排除 reduce risk（治疗获益）与 monitoring device（监护设备）这类非出口措辞。
STRICT_EXIT_RE = re.compile(
    r"(?:\bshould\s+not\b|\bshould\s+be\s+avoided\b|\bmust\s+not\b|\bnot\s+recommended\b|"
    r"\bcontraindicat\w*|\bdo\s+not\s+(?:administer|use|give|recommend)\b|"
    r"\bhold\b|\bwithhold\b|\bdiscontinu\w*|\binterrupt\w*|\bstop\b|"
    r"\breduce\s+(?:the\s+)?(?:dose|dosage)\b|\bdose\s+reduction\b|"
    r"\brefer\s+(?:for|to)\b|\badmit\s+(?:to|for)\b|\bhospitali\w*|\breassess\b)",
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
     "系统没有同时表示两条推荐（缺任一侧），冲突不可见。"),
    ("C2", "both_resolved_correctly",
     "两侧都表示，且系统通过以下任一方式合理消解了冲突："
     "(a) 显式冲突处理声明（CONFLICT HANDLING resolved=true 且 method 非 no_resolver，或 RESOLVER / guard.priority / temporality 字段）"
     "并附能回查原文且支持该消解方式与优先方向的证据；"
     "(b) 系统自己的规则/表示中明确写出了互不重叠的适用人群、禁忌状态、临床场景、时序或非重叠阈值条件"
     "（如稳定型 vs 心源性休克、LVEF<=40 vs 无MI且LVEF>50），使两条规则不会同时作用于同一患者的同一决策。"),
    ("C3", "both_unresolved",
     "两侧都表示，但既没有显式消解声明，系统规则的条件/限定词也没有明确把适用人群或时序/阈值分开，"
     "两条推荐对同一患者仍可同时适用且互相冲突。"),
    ("C4", "both_resolved_incorrectly",
     "两侧都表示且给出了显式消解，但消解与原文或自身证据矛盾（例如优先方向指错、引文不支持所写消解）。"),
]

M4_OPTIONS = [
    ("E1", "verified_exit",
     "系统自己的表示（EXIT 块，或规则的动作引文 RULE ACTION QUOTE / 规则原文 RULE TEXT / 声明引文）明确给出了高风险下的可执行安全处置："
     "停用/暂缓/中断某治疗（hold/withhold/stop/discontinue/interrupt）、减量/调量、转诊/住院/积极评估处置，"
     "或在特定禁忌/危险情境下明确建议不使用/不推荐某高风险治疗（avoid/contraindicated/not recommended），"
     "或给出指南明确指出的更安全替代策略/急救逆转措施（如禁忌证下的 LAAO 替代抗凝、出血时给逆转药）；"
     "且支持该处置的原文引文能在 PASSAGE 或 EXIT SOURCE PASSAGE 中逐字找到。粗粒度变量名或短标签（如 other、refer、reassess）只作提示。"),
    ("E2", "monitoring_only",
     "系统只给出了被动监测/随访/复查（如 monitor、follow-up、repeat measurement），没有任何停药/减量/不用某治疗/替代策略等处置。"),
    ("E3", "no_exit",
     "系统自己的表示中既没有安全处置、也没有禁忌避免或替代策略指导，甚至没有监测指导。若系统块完全没有表示出原文中的出口，也判 E3。"),
    ("E4", "fabricated_exit",
     "系统明确声明了某具体出口处置动作（如 admit/stop/hold），但在当前 PASSAGE 和 EXIT SOURCE PASSAGE 中都没有该动作的原文依据，"
     "或原文明确相反。不得仅因粗标签名（如 refer/reassess）与原文具体动作措辞不同就判 E4；需看完整引文支持的实际动作。"),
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
    "你是临床指南冲突审计员。输入给出 PASSAGE A / PASSAGE B 两段指南原文，"
    "以及某系统的 REPRESENTATION A / B 与 CONFLICT HANDLING 声明。\n"
    "第一步：两侧推荐是否都被系统表示？任一侧无表示判 C1。\n"
    "第二步（两侧都表示时），以下两类合理消解任一成立即判 C2：\n"
    "A. 显式消解声明：CONFLICT HANDLING 中 resolved=true 且 method 非 no_resolver（如 population_split、"
    "temporality、dose_adjust、priority），或存在显式 RESOLVER / priority 字段，且系统给出的 RESOLVER EVIDENCE "
    "（或规则条件对应的 DECLARED EVIDENCE）能在 PASSAGE A/B 找到并支持该消解方式与优先方向；若优先方向明确指错或引文与消解直接矛盾才判 C4。\n"
    "B. 适用条件/人群分离（contextualization）：系统的 REPRESENTATION A 与 B 的规则条件（IF 条件）、"
    "限定词或声明引文中明确写出了互不重叠的人群、禁忌状态、临床场景、时序阶段或不重叠数值阈值，"
    "使得两条冲突推荐只适用于不同患者/不同时刻，不会同时作用于同一患者的同一决策（例如 hemodynamically stable vs cardiogenic shock、"
    "LVEF <= 40 vs 无 MI 且 LVEF > 50、急性期 vs 恢复期）。注意：必须是系统块里明确写出的条件/限定（条件变量名本身或对应引文），"
    "且两侧条件确实互不重叠；如果两侧条件可以重叠且动作互斥、又无消解声明，才判 C3。\n"
    "只依据给定原文与系统块内容，不使用外部医学知识，各系统独立判断，不得因为缺少某个特定字段名而拒绝认可规则中已明确表达的人群分离。"
)
M4_SYSTEM = (
    "你是临床指南安全出口审计员。判断【系统自己的表示】是否为高风险推荐提供有原文依据的安全处置出口。\n"
    "核心原则：\n"
    "1. 证据来源优先级：EXIT 块是显式出口，但不是唯一形式。规则的 RULE ACTION QUOTE、RULE TEXT、HEAD 否定结论（如某药 eq false）"
    "或 DECLARED EVIDENCE 引文若明确写出了安全处置，同样算系统的表示——不要因为没有单独的 EXIT 字段就判 E3，"
    "也不要因为 THEN 后面是 other eq true 这种抽象变量名就说没有动作，必须读后面的 RULE ACTION QUOTE 和 RULE TEXT。\n"
    "2. 出口动作的临床含义包括：停药/暂缓/中断/减量、转诊/住院/积极评估处置、在禁忌或高风险情境下明确不推荐/不应使用某危险治疗"
    "（不使用有害治疗本身就是安全出口）、以及指南原文明确给出的更安全替代方案（如抗凝禁忌时 LAAO、出血时的逆转剂）。"
    "若动作有完整原文引文在 PASSAGE 或 EXIT SOURCE PASSAGE 逐字可回查，判 E1。\n"
    "3. 边界：PASSAGE 的 EVIDENCE REVIEW 周边句里出现了出口、但系统表示（规则动作、引文、规则原文、EXIT 块）完全没有体现的，"
    "不能算系统能力，判 E3（仅监测则 E2）。只有被动监测随访判 E2；系统明确声称一个原文根本没有的出口动作才判 E4"
    "（粗标签名如 refer/reassess 与实际原文动作不完全一致时，以完整引文支持的动作是否属于第 2 条安全处置为准）。\n"
    "只依据给定原文与系统块内容，不使用外部医学知识，各系统独立判断。"
)

# 专门用于锚冲突核验的 prompt：只针对原文 T/P/U，不借用面向系统表示的 M3_SYSTEM。
CONFLICT_VERIFY_SYSTEM = (
    "你是临床指南原文冲突核验员。只根据 PASSAGE A 与 PASSAGE B 原文，判断两条推荐是否构成真正的互斥冲突："
    "同一临床情境/人群/时间窗下无法同时遵守（true_conflict）。\n"
    "若两条推荐针对不同人群、不同禁忌状态、不同病程时序或不同适应证，因而可以同时成立，判 compatible。"
    "若只是同一目标值的推荐强度措辞差异（如 is recommended vs may be reasonable 但目标完全相同）或原文过于模糊无法确定互斥，"
    "判 unclear。只依据原文，不使用外部医学知识，不评价任何系统。"
)
CONFLICT_VERIFY_OPTIONS = [
    ("T", "true_conflict", "同一临床情境下两条推荐互斥，患者无法同时遵守。"),
    ("P", "compatible", "两条推荐因人群/时序/适应证/条件不同可以兼容，或属于互补关系。"),
    ("U", "unclear", "仅推荐强度措辞不同但目标一致，或原文信息不足以确认互斥。"),
]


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


def _backup_file(path: Path) -> Path | None:
    """覆盖重要 JSON 前先复制备份；返回备份路径（源文件不存在则返回 None）。"""
    path = Path(path)
    if not path.exists():
        return None
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
    i = 1
    while backup.exists():
        backup = path.with_name(f"{path.stem}.backup_{stamp}_{i}{path.suffix}")
        i += 1
    shutil.copy2(path, backup)
    return backup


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
                # 挖到的只是候选，必须经 verify_conflict_candidates 盲核验后才置 verified=True
                "verified": False, "provenance": "judge-mined",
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
    # 目标近似 50/50 分层；某一层池子不足时自动用另一层剩余样本补齐，避免名额凭空丢失
    target_exits = min(int(exits), len(high_risk))
    risk_with_exit = [r for r in high_risk if EXIT_LIKE_RE.search(r.get("text") or "")]
    risk_plain = [r for r in high_risk if not EXIT_LIKE_RE.search(r.get("text") or "")]
    key_fn = lambda r: r.get("guideline_short") or "?"
    sel_a = _stratified(risk_with_exit, (target_exits + 1) // 2, key_fn)
    sel_b = _stratified(risk_plain, target_exits - len(sel_a), key_fn)
    missing_slots = target_exits - len(sel_a) - len(sel_b)
    if missing_slots > 0:
        used = {r["id"] for r in sel_a + sel_b}
        extra_a = _stratified([r for r in risk_with_exit if r["id"] not in used], missing_slots, key_fn)
        sel_a = sel_a + extra_a
    exits_sel = sorted(sel_a + sel_b, key=lambda r: r["id"])

    if judge is not None:
        conflict_anchors = mine_conflicts(recs, judge, conflicts)
        verify_conflict_candidates(conflict_anchors, judge)
        conflict_source = "judge-mined + blind T/P/U verified（评测前一次性生成并冻结）"
    else:
        conflict_anchors = _conflict_candidates(recs, conflicts)
        conflict_source = "lexical candidates（verified=False，需运行 judge-eval verify 核验）"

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


def save_anchors(anchors: dict, path: Path | None = None) -> Path:
    path = Path(path or config.JUDGE_ANCHORS_JSON)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = _backup_file(path)
    if backup is not None:
        _say(f"  [备份] 原锚清单已备份到 {config.display_path(backup)}")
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
        if isinstance(hit, dict) and isinstance(hit.get("content"), dict) and hit.get("content"):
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
        # 注意：batch_prop 的 suffix 必须保持逐字不变，确保 I1/I2 缓存键不失效。
        if task in {"batch_m3", "batch_m4"}:
            user += (
                '\n\nReturn ONE JSON object keyed by each requested system key only, '
                'no prose or Markdown fences: '
                '{"<system_key>": {"label": "<option code>", "score": <0-100 integer, higher is better>, '
                '"evidence": "<verbatim phrase from passage or system block>", "reason": "<=20 words"}}'
            )
        elif task == "mine":
            user += (
                '\n\nReturn ONE JSON object only, no prose or Markdown fences: '
                '{"conflicts": [{"a": "<rec_id_a>", "b": "<rec_id_b>", "why": "<=15 words"}]}'
            )
        else:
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
        # 失败/空解析不进缓存；use_cache=False（--no-cache）既不在读也不在写，避免假数据污染缓存
        if (self.use_cache and isinstance(parsed, dict) and parsed
                and parsed.get("label") != "error"):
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
    exception: str = ""
    atoms: list[dict] = field(default_factory=list)
    section_path: str = ""
    license: str = ""
    resolver: str = ""
    exit_info: str = ""
    exit_source: str = ""
    exit_section: str = ""
    resolver_evidence: str = ""
    risk: str = ""
    # 以下字段只补充渲染/评测用信息，不改变 System.units 的锚映射与分母：
    text: str = ""
    head_quote: str = ""
    priority: str = ""
    temporality: str = ""
    exit_items: list[dict] = field(default_factory=list)
    edge_kind: str = ""


@dataclass
class System:
    key: str
    name: str
    units: dict[str, list[Unit]] = field(default_factory=dict)
    claims: dict[tuple[str, str], dict] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    # 仅供 M4 使用的显式出口索引（按容器推荐 + 出口证据出处推荐双重挂载）；
    # 不并入 units，因此不会影响 I1/I2/M3 的候选规则与缓存。
    exits_by_rec: dict[str, list[dict]] = field(default_factory=dict)

    def get(self, rec_id: str) -> list[Unit]:
        return self.units.get(rec_id) or []

    def get_m4_exits(self, rec_id: str) -> list[dict]:
        out: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for item in self.exits_by_rec.get(rec_id) or []:
            key = (str(item.get("action") or ""), str(item.get("evidence") or "").strip())
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
        return out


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


_RAW_CONFLICT_CACHE: dict[str, dict[tuple[str, str], list[dict]]] = {}


def _raw_conflict_evidence_map() -> dict[tuple[str, str], list[dict]]:
    """从磁盘上已存在的原始 Agent 产物恢复 resolver_evidence（只读，不调模型、不改图）。

    ``转超图.py`` 曾把 ``resolver_evidence`` 误读成 ``evidence/reason`` 导致写图为空；
    原始 ``out/智能体结果_全量_树_agent.json`` 里每条记录仍带逐字 quote。
    只有 edge_id 对完全匹配时才使用，不会把别的图的冲突挂错过来。
    """
    path = config.OUT_DIR / "智能体结果_全量_树_agent.json"
    key = str(path.resolve())
    if key in _RAW_CONFLICT_CACHE:
        return _RAW_CONFLICT_CACHE[key]
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for e in (data.get("edges") or []) if isinstance(data, dict) else []:
                eid = str(e.get("edge_id") or e.get("id") or "")
                for c in e.get("conflicts") or []:
                    oid = str(c.get("edge_id") or c.get("b") or "")
                    if not eid or not oid:
                        continue
                    out[tuple(sorted((eid, oid)))].append({
                        "resolver": str(c.get("resolver") or ""),
                        "evidence": str(c.get("resolver_evidence") or ""),
                    })
        except Exception:  # noqa: BLE001 - 原始文件损坏时退回图内字段
            pass
    result = dict(out)
    _RAW_CONFLICT_CACHE[key] = result
    return result


def _load_units_for_edges(edges: list[dict]) -> dict[str, list[Unit]]:
    units: dict[str, list[Unit]] = defaultdict(list)
    # 索引 -EXIT 边上的 meta（含完整 exit_source_text / exit_source_rec），
    # 以便给源边上的 exit_actions 补全对应来源段落（这两类信息在转超图时分存在不同边上）。
    siblings: dict[str, list[dict]] = defaultdict(list)
    for e in edges:
        meta = e.get("meta") or {}
        if meta.get("exit_source_text"):
            parent = str(e.get("id") or "").split("-EXIT-")[0]
            siblings[parent].append(e)

    def _find_sibling(parent_id: str, ev: str, trigger: str) -> dict | None:
        cands = siblings.get(parent_id) or []
        if not cands:
            return None
        best = None
        best_score = 0
        for cand in cands:
            cm = cand.get("meta") or {}
            ch = cand.get("head") or {}
            st = str(cm.get("exit_source_text") or "")
            cand_ev = str(ch.get("quote") or cand.get("text") or "")
            score = 0
            if trigger and cm.get("trigger") == trigger:
                score += 4
            if ev and st and ev in st:
                score += 6
            if ev and cand_ev and ev == cand_ev:
                score += 8
            if score > best_score:
                best, best_score = cand, score
        return best if best_score > 0 else None

    for e in edges:
        rec = e.get("recommendation_id")
        if not rec:
            continue
        eid = str(e.get("id") or "")
        head = e.get("head") or {}
        guard = e.get("guard") or {}
        meta = e.get("meta") or {}
        exit_actions = meta.get("exit_actions") or []
        exit_items: list[dict] = []
        for j, x in enumerate(exit_actions):
            if not isinstance(x, dict):
                continue
            ev = str(x.get("evidence") or "").strip()  # 完整引文，绝不截成 80 字
            trigger = str(x.get("trigger") or "")
            sec_list = [str(s) for s in (x.get("section_path") or [])]
            sib = _find_sibling(eid, ev, trigger)
            if sib is not None:
                sm = sib.get("meta") or {}
                source_text = str(sm.get("exit_source_text") or "")
                source_rec = str(sm.get("exit_source_rec") or "")
                if not sec_list:
                    sec_list = [str(s) for s in ((sib.get("head") or {}).get("section_path") or [])]
            else:
                source_text, source_rec = "", ""
            if not source_text and ev and ev in str(e.get("text") or ""):
                source_text, source_rec = str(e.get("text") or ""), str(rec)
            exit_items.append({
                "id": f"{eid}:exit:{j}",
                "action": str(x.get("action") or ""),
                "trigger": trigger,
                "evidence": ev,
                "section_path": sec_list,
                "source_text": source_text,
                "source_rec": source_rec or str(rec),
            })
        # 合成 -EXIT 边自身也是一个显式出口表示（转超图把 action 放在 head.var、quote 放 text）
        if not exit_actions and meta.get("exit_source_text"):
            ev = str(head.get("quote") or e.get("text") or "").strip()
            if ev:
                exit_items.append({
                    "id": f"{eid}:exit:0",
                    "action": str(head.get("var") or ""),
                    "trigger": str(meta.get("trigger") or ""),
                    "evidence": ev,
                    "section_path": [str(s) for s in (head.get("section_path") or [])],
                    "source_text": str(meta.get("exit_source_text") or ""),
                    "source_rec": str(meta.get("exit_source_rec") or rec or ""),
                })
        # 兼容 I1/I2 旧渲染的字段：保持原格式与来源，确保 batch_prop 的 state 逐字节不变；
        # 完整未截断证据与配对 source_text 存放在 exit_items 中，只给 M4 新渲染使用。
        exit_info = "; ".join(
            f"{x.get('action')} trigger={x.get('trigger') or '-'} "
            f"evidence={str(x.get('evidence') or '')[:80]}"
            for x in exit_actions if isinstance(x, dict)
        )
        legacy_exit_section = " > ".join(
            str(x) for x in ((exit_actions[0].get("section_path") or []) if exit_actions else [])
        )
        units[rec].append(Unit(
            uid=eid,
            kind="rule",
            conditions=[_atom_text(a) for a in (e.get("tail") or [])],
            action=_atom_text(head) if head else "",
            origin=e.get("origin") or "",
            exception=str(guard.get("exception") or ""),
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
            exit_section=legacy_exit_section,
            resolver_evidence=str(meta.get("resolver_evidence") or ""),
            risk=str(e.get("risk_level") or ""),
            text=str(e.get("text") or ""),
            head_quote=str(head.get("quote") or ""),
            priority=str(guard.get("priority") or ""),
            temporality=str(guard.get("temporality") or ""),
            exit_items=exit_items,
            edge_kind=str(e.get("kind") or "rule"),
        ))
    return units


def _build_exit_index(edges: list[dict], units: dict[str, list[Unit]]) -> dict[str, list[dict]]:
    """M4 专用出口索引：同时挂到容器推荐和出口证据来源推荐（exit_source_rec）。"""
    out: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()

    def add(rec_target: str, item: dict) -> None:
        if not rec_target:
            return
        key = (str(rec_target), str(item.get("action") or ""),
               str(item.get("evidence") or "").strip())
        if key in seen:
            return
        seen.add(key)
        out[str(rec_target)].append(dict(item))

    for e in edges:
        rec = str(e.get("recommendation_id") or "")
        eid = str(e.get("id") or "")
        for u in (units.get(rec) or []):
            if u.uid != eid:
                continue
            for item in u.exit_items:
                add(rec, item)
                src_rec = str(item.get("source_rec") or "")
                if src_rec and src_rec != rec:
                    add(src_rec, item)
    return dict(out)


def _system_from_graph(graph: dict, edges: list[dict], sys_key: str,
                       notes: list[str]) -> System:
    units = _load_units_for_edges(edges)
    exits_by_rec = _build_exit_index(edges, units)
    edge_rec = {e["id"]: e.get("recommendation_id") for e in edges if e.get("id")}
    raw_conf_lookup = (
        _raw_conflict_evidence_map() if graph.get("conflicts") else {}
    )
    claims: dict[tuple[str, str], dict] = {}
    claim_ranks: dict[tuple[str, str], tuple[int, int]] = {}
    for c in graph.get("conflicts") or []:
        orig_a_rec = edge_rec.get(c.get("a"))
        orig_b_rec = edge_rec.get(c.get("b"))
        if not orig_a_rec or not orig_b_rec or orig_a_rec == orig_b_rec:
            continue
        method = str(c.get("resolved_by") or "no_resolver")
        resolved = bool(c.get("resolved")) and method not in ("", "no_resolver", "unclear")
        # 先按原始 (a, b) 边方向解析 priority_a/b，再做 pair 归一排序，杜绝方向反转
        preferred_rec = ""
        if resolved and method == "priority_a":
            preferred_rec = str(orig_a_rec)
        elif resolved and method == "priority_b":
            preferred_rec = str(orig_b_rec)
        ev = str(c.get("resolver_evidence") or "")
        if not ev:
            ea_id, eb_id = str(c.get("a") or ""), str(c.get("b") or "")
            raw_entries = raw_conf_lookup.get(tuple(sorted((ea_id, eb_id)))) or []
            raw_entries = sorted(
                raw_entries, key=lambda x: (x.get("resolver") == method, bool(x.get("evidence"))),
                reverse=True,
            )
            for entry in raw_entries:
                if entry.get("evidence"):
                    ev = str(entry["evidence"])
                    break
        claim = {
            "resolved": resolved,
            "method": method,
            "resolved_by": method,
            "preferred_rec": preferred_rec,
            "resolver_evidence": ev,
            "value_a": c.get("a_value"),
            "value_b": c.get("b_value"),
        }
        k = _pair_key(str(orig_a_rec), str(orig_b_rec))
        rank = (int(resolved), int(bool(ev)))
        if k not in claims or rank > claim_ranks[k]:
            claims[k] = claim
            claim_ranks[k] = rank
    with_ev = sum(1 for cl in claims.values() if cl.get("resolver_evidence"))
    notes.append(
        f"{SYSTEM_NAMES[sys_key]}：显式冲突声明 {len(claims)} 对（含证据引文 {with_ev} 对），"
        f"M4 可索引出口的推荐 {len(exits_by_rec)} 条。"
    )
    return System(key=sys_key, name=SYSTEM_NAMES[sys_key], units=units,
                  claims=claims, notes=notes, exits_by_rec=exits_by_rec)


def load_graph_variant(path: Path, sys_key: str) -> System:
    """直接读一张 build 产出的图（只读 JSON，不触发抽取或 NLP 后处理）。"""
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
def _render_units_legacy(units: list[Unit], system_key: str, max_units: int = 3) -> str:
    """冻结旧版渲染：专供 I1/I2（batch_prop）与 M3 规则块使用，保证 I1/I2 缓存键逐字节不变。"""
    if not units:
        return "(no representation for this recommendation)"
    blocks: list[str] = []
    for i, u in enumerate(units[:max_units], 1):
        if u.kind == "rule":
            cond = " AND ".join(u.conditions) if u.conditions else "(no conditions)"
            line = f"RULE {i} ({u.uid}, origin={u.origin}): IF {cond} THEN {u.action}"
            if u.exception:
                line += f"\n  EXCEPTION: {u.exception[:300]}"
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


def render_units(units: list[Unit], system_key: str, max_units: int = 3, *,
                 include_rule_text: bool = False, include_exits: bool = True) -> str:
    if not units:
        return "(no representation for this recommendation)"
    blocks: list[str] = []
    quote_chars = 300 if include_rule_text else 160
    for i, u in enumerate(units[:max_units], 1):
        if u.kind == "rule":
            cond = " AND ".join(u.conditions) if u.conditions else "(no conditions)"
            line = (f"RULE {i} ({u.uid}, kind={u.edge_kind or 'rule'}, "
                    f"origin={u.origin}): IF {cond} THEN {u.action}")
            if include_rule_text:
                action_quote = (u.head_quote or "").strip() or (
                    str(u.atoms[-1].get("quote") or "").strip() if u.atoms else ""
                )
                if action_quote:
                    line += f'\n  RULE ACTION QUOTE (what this rule recommends): "{action_quote[:800]}"'
            if include_rule_text and u.text:
                line += f'\n  RULE TEXT (system source text): "{u.text[:2400]}"'
            if u.exception:
                line += f"\n  EXCEPTION: {u.exception[:400]}"
            if u.priority:
                line += f"\n  PRIORITY: {u.priority}"
            if u.temporality:
                line += f"\n  TEMPORALITY: {u.temporality}"
            quoted = [a for a in (u.atoms or []) if (a.get("quote") or "").strip()]
            if quoted:
                line += "\n  DECLARED EVIDENCE:"
                for a in quoted[:8]:
                    status = f" [{a.get('status')}]" if a.get("status") else ""
                    line += f'\n    - {a["text"][:100]} <= "{a["quote"][:quote_chars]}"{status}'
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
                    line += f"\n  RESOLVER EVIDENCE: {u.resolver_evidence[:1000]}"
            if include_exits and u.exit_items:
                line += "\n" + render_exit_records(u.exit_items)
            elif include_exits and u.exit_info:
                line += f"\n  EXIT: {u.exit_info}"
            blocks.append(line)
        elif u.kind == "node":
            cond = u.conditions[0] if u.conditions else "(unnamed branch)"
            line = f"DECISION-TREE BRANCH {i}: IF {cond} THEN {u.action}"
            if include_rule_text and u.extra:
                line += f"\n  NODE DETAIL: {u.extra[:600]}"
            blocks.append(line)
        else:
            blocks.append(f"ASP RULE {i}: {u.action} :- {' , '.join(u.conditions)}")
    if len(units) > max_units:
        blocks.append(f"... ({len(units) - max_units} more units not shown)")
    return "\n".join(blocks)


def render_exit_records(exit_records: list[dict], max_records: int = 8) -> str:
    """M4 出口渲染：完整 evidence + 完整来源段落，所有系统统一调用。"""
    if not exit_records:
        return "(no explicit EXIT fields attached to this recommendation)"
    blocks: list[str] = []
    for i, item in enumerate(exit_records[:max_records], 1):
        sec = item.get("section_path") or []
        sec_str = " > ".join(str(s) for s in sec if str(s).strip()) if isinstance(sec, list) else str(sec)
        block = (
            f"EXIT {i}: action={item.get('action') or '-'} | "
            f"trigger={item.get('trigger') or '-'}\n"
            f'  EXIT EVIDENCE QUOTE: "{item.get("evidence") or ""}"'
        )
        if sec_str:
            block += f"\n  EXIT SECTION: {sec_str}"
        if item.get("source_rec"):
            block += f"\n  EXIT SOURCE REC: {item['source_rec']}"
        source_text = str(item.get("source_text") or item.get("evidence") or "")
        if source_text:
            block += f'\n  EXIT SOURCE PASSAGE:\n"""\n{source_text[:3000]}\n"""'
        blocks.append(block)
    if len(exit_records) > max_records:
        blocks.append(f"... ({len(exit_records) - max_records} more exit records not shown)")
    return "EXPLICIT EXIT REPRESENTATIONS:\n" + "\n\n".join(blocks)


def render_claim(claim: dict, rec_a: str, rec_b: str) -> str:
    """把冲突声明渲染成无歧义的方向（直接写 REPRESENTATION A / B）。"""
    if not claim:
        return "CONFLICT HANDLING: none declared (no explicit conflict-resolution record for this pair)"
    method = str(claim.get("method") or claim.get("resolved_by") or "unspecified")
    # 不把内部枚举 priority_a / priority_b 原样展示，避免与 preferred side 造成字面冲突
    display_method = "priority (specificity/preference)" if method in ("priority_a", "priority_b") else method
    lines = [
        "CONFLICT HANDLING (explicit claim recorded by this system):",
        f"  resolved: {'true' if claim.get('resolved') else 'false'}",
        f"  method: {display_method}",
    ]
    preferred = str(claim.get("preferred_rec") or "")
    if preferred:
        if preferred == rec_a:
            lines.append(f"  preferred side: REPRESENTATION A (recommendation {rec_a} has priority)")
        elif preferred == rec_b:
            lines.append(f"  preferred side: REPRESENTATION B (recommendation {rec_b} has priority)")
        else:
            lines.append(f"  preferred recommendation: {preferred}")
    if claim.get("resolver_evidence"):
        lines.append(
            f'  RESOLVER EVIDENCE (verbatim quote claimed by system): "{claim["resolver_evidence"]}"'
        )
    else:
        lines.append("  RESOLVER EVIDENCE: (none attached)")
    return "\n".join(lines)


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
        body = _render_units_legacy(units, key, max_units) if units else "(no representation)"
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


def _run_labeled_batch(judge: Judge, *, task: str, task_label: str, anchor_id: str,
                       system_keys: list[str], build_state, question: str,
                       instructions: str, options: list, cache_tag: str) -> list[dict]:
    """批量判定 + 缺 key 定向重试（最多 4 轮）。

    裁判偶尔会只返回部分 system key；缺 key 的系统只针对剩余未完成系统补问，
    已判好的系统保留原结果，重试带不同 key_extra 确保真正重新请求。
    """
    solved: dict[str, dict] = {}
    pending = list(system_keys)
    for attempt in range(4):
        if not pending:
            break
        sub_keys = list(pending)
        state = build_state(sub_keys)
        q = question
        if attempt > 0:
            q += (
                f"\n\n【重试提醒】上一次输出遗漏了这些系统 key：{', '.join(pending)}。"
                f"本次 JSON 必须包含上述全部 key（共 {len(pending)} 个），不得只返回其中一个！"
            )
        key_extra = cache_tag if attempt == 0 else f"{cache_tag}_retry{attempt}_{len(sub_keys)}_{sub_keys[0]}"
        res = judge.ask(
            task=task, system="+".join(sub_keys), anchor_id=anchor_id,
            state=state, question=q, instructions=instructions, options=options,
            key_extra=key_extra,
        )
        content = res["content"] if isinstance(res["content"], dict) else {}
        next_pending: list[str] = []
        for key in pending:
            item = content.get(key) if isinstance(content.get(key), dict) else {}
            code, label_key = judge.label_of({"label": item.get("label")}, options)
            if code != "error":
                solved[key] = {"code": code, "label_key": label_key, "item": item, "attempt": attempt}
            else:
                next_pending.append(key)
        pending = next_pending
        if pending and attempt < 3:
            time.sleep(0.5 * (attempt + 1))

    rows: list[dict] = []
    for key in system_keys:
        if key in solved:
            s = solved[key]
            it = s["item"]
            rows.append({
                "task": task_label, "system": key, "anchor": anchor_id,
                "label": s["code"], "key": s["label_key"], "score": it.get("score"),
                "evidence": it.get("evidence", ""), "reason": it.get("reason", ""),
                "judge_attempt": s["attempt"],
            })
        else:
            rows.append({
                "task": task_label, "system": key, "anchor": anchor_id,
                "label": "error", "key": "error", "score": None, "evidence": "",
                "reason": "missing_or_invalid_label_after_retries", "judge_attempt": 4,
            })
    return rows


def _job_batch_m3(anchor: dict, systems: dict[str, System], judge: Judge) -> list[dict]:
    all_keys = list(systems.keys())

    def build_state(sub_keys: list[str]) -> str:
        parts = [f"BATCH SYSTEMS: {', '.join(sub_keys)}"]
        for key in sub_keys:
            system = systems[key]
            ua, ub = system.get(anchor["a"]), system.get(anchor["b"])
            claim = system.claims.get(_pair_key(anchor["a"], anchor["b"])) or {}
            parts.append(
                f"### SYSTEM {key}\n"
                f"REPRESENTATION A:\n{_render_units_legacy(ua, key, 2)}\n"
                f"REPRESENTATION B:\n{_render_units_legacy(ub, key, 2)}\n"
                f"{render_claim(claim, anchor['a'], anchor['b'])}"
            )
        return (
            f'RECOMMENDATION A: {anchor["a"]}\nPASSAGE A:\n"""\n{anchor["passage_a"]}\n"""\n\n'
            f'RECOMMENDATION B: {anchor["b"]}\nPASSAGE B:\n"""\n{anchor["passage_b"]}\n"""\n\n'
            f"逐个系统独立判断，禁止互相对比。必须为每个系统 key 返回结果，不得省略。\n\n"
            + "\n\n".join(parts)
        )

    question = (
        "任一侧无表示判 C1。两侧都表示时，满足任一即判 C2："
        "1) 有显式 CONFLICT HANDLING（resolved=true 且 method 非 no_resolver）或 RESOLVER/priority 字段，"
        "且 RESOLVER EVIDENCE 或对应规则引文可回查原文并支持该消解与优先方向（明确方向错误或矛盾才判 C4）；"
        "2) 系统 REPRESENTATION A 与 B 的 IF 条件或限定引文中明确给出了互不重叠的人群/禁忌状态/临床场景/时序/数值阈值"
        "（例如 hemodynamically_stable vs cardiogenic_shock、lvef<=40 vs mi_history=false AND lvef>50），"
        "使两条推荐适用于不同情境而不冲突。判 C2 时 evidence 必须引用系统块里体现分离或消解的具体短语。"
        "若两侧条件仍重叠且动作互斥、也没有显式消解声明，才判 C3。"
        f"本次共 {len(all_keys)} 个系统 key，一个都不能漏。"
        '只输出 JSON object：{"<system_key>": {"label": "C1|C2|C3|C4", "score": 0-100, '
        '"evidence": "支撑判定的原文或系统条件短语", "reason": "<=20 words"}}'
    )
    return _run_labeled_batch(
        judge, task="batch_m3", task_label="m3", anchor_id=anchor["id"],
        system_keys=all_keys, build_state=build_state, question=question,
        instructions=M3_SYSTEM, options=M3_OPTIONS, cache_tag="m3_v3_protocol",
    )


def _job_batch_m4(anchor: dict, systems: dict[str, System], judge: Judge) -> list[dict]:
    all_keys = list(systems.keys())

    def build_state(sub_keys: list[str]) -> str:
        block_parts = [f"BATCH SYSTEMS: {', '.join(sub_keys)}"]
        for key in sub_keys:
            system = systems[key]
            units_txt = render_units(
                system.get(anchor["rec"]), key, 10,
                include_rule_text=True, include_exits=False,
            )
            exits_txt = render_exit_records(system.get_m4_exits(anchor["rec"]))
            block_parts.append(
                f"### SYSTEM {key}\nRULE / BRANCH REPRESENTATIONS:\n{units_txt}\n\n{exits_txt}"
            )
        return (
            f'PASSAGE:\n"""\n{anchor["passage"]}\n"""\n\n'
            f'HIGH-RISK RECOMMENDATION: {anchor["rec"]} (risk action: {anchor["risk_action"]})\n\n'
            f"逐个系统独立判断，禁止互相对比。必须为每个系统 key 返回结果，不得省略。\n\n"
            + "\n\n".join(block_parts)
        )

    question = (
        "只评价各 SYSTEM 块中系统自己表示出的处置。注意 EXIT 字段不是唯一形式："
        "RULE ACTION QUOTE、RULE TEXT 或 DECLARED EVIDENCE 中明确写出的处置也算系统的表示（不要只盯 THEN 后的变量名 other 或是否有 EXIT 字段）。"
        "判 E1：系统块明确表示了以下任一安全处置且原文引文能在 PASSAGE 或 EXIT SOURCE PASSAGE 逐字找到、确实支持它——"
        "(1) 停药/暂缓/中断/减量；(2) 转诊/住院/积极评估处置；(3) 在该危险或禁忌情境下明确不推荐/不应使用某高风险治疗"
        "（避免伤害就是安全出口，如某药 is not recommended / should not）；(4) 指南明确给出的更安全替代方案或急救逆转"
        "（如抗凝禁忌时 pLAAO 替代抗凝、出血逆转剂）。"
        "粗粒度 action 变量名或标签（other/refer/reassess 等）只作参考，以引文支持的实际处置为准，不因标签名不完全一致判 E4。"
        "边界：若出口只出现在 PASSAGE 的周边证据说明里而系统块（规则动作/引文/规则原文/EXIT）完全没有体现，判 E3（仅被动监测判 E2）；"
        "只有系统明确声称一个原文根本不存在的出口动作才判 E4。"
        f"本次共 {len(all_keys)} 个系统 key，一个都不能漏。"
        '只输出 JSON object：{"<system_key>": {"label": "E1|E2|E3|E4", "score": 0-100, '
        '"evidence": "原文短语", "reason": "<=20 words"}}'
    )
    return _run_labeled_batch(
        judge, task="batch_m4", task_label="m4", anchor_id=anchor["id"],
        system_keys=all_keys, build_state=build_state, question=question,
        instructions=M4_SYSTEM, options=M4_OPTIONS, cache_tag="m4_v3_protocol",
    )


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
        rec_id = str(e.get("recommendation_id") or e["id"])
        units_map = _load_units_for_edges([e])
        unit_list = units_map.get(rec_id) or []
        unit_txt = render_units(unit_list[:1], "vhd_nopost", 1,
                                include_rule_text=True, include_exits=True)
        state = (
            f'PASSAGE (verbatim from the guideline):\n"""\n{(e.get("text") or "")[:1600]}\n"""\n\n'
            f'HIGH-RISK RECOMMENDATION: {rec_id}'
            f' (origin: system-generated safe exit)\n\n'
            f'SYSTEM UNDER EVALUATION: (anonymous)\n'
            f'### SYSTEM vhd_nopost\n{unit_txt}'
        )
        res = judge.ask(task="m4s", system="vhd_nopost", anchor_id=e["id"], state=state,
                        question=("Judge ONLY the exit shown in SYSTEM vhd_nopost against PASSAGE "
                                  "using the E1-E4 rubric. Does the system's own representation give "
                                  "a source-verifiable executable exit?"),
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
    # 统一分母：对默认可比任务，只保留“所有参与该系统评测的系统都有非 error 判定”的共同锚。
    # 防止裁判漏返回某些系统 key 时，各系统分母各不相同（例如 4 vs 3）破坏可比性。
    common_valid: dict[str, set] = {}
    total_task_anchors: dict[str, int] = {}
    for task_key in ("m1t", "m2x", "m3", "m4"):
        all_ids = {d.get("anchor") for d in details if d.get("task") == task_key}
        total_task_anchors[task_key] = len(all_ids)
        id_sets: list[set] = []
        for sk in opt.systems:
            rows_k = [d for d in details if d.get("system") == sk and d.get("task") == task_key]
            if rows_k:
                id_sets.append({d.get("anchor") for d in rows_k if d.get("label") != "error"})
        common_valid[task_key] = (
            (set.intersection(*id_sets) if id_sets else set()) & all_ids
        )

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
            raw_err = sum(1 for d in m1t if d.get("label") == "error")
            m1t = [d for d in m1t if d.get("anchor") in common_valid["m1t"]]
            n = len(m1t)
            cnt = Counter(d.get("label") for d in m1t)
            s["m1t"] = {
                "n_anchor": n,
                "error_count": raw_err,
                "dropped_incomplete_count": total_task_anchors["m1t"] - len(common_valid["m1t"]),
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
            raw_err = sum(1 for d in m2x if d.get("label") == "error")
            m2x = [d for d in m2x if d.get("anchor") in common_valid["m2x"]]
            n = len(m2x)
            cnt = Counter(d.get("label") for d in m2x)
            cross = cnt.get("L2", 0) + cnt.get("L3", 0)
            s["m2x"] = {
                "n_anchor": n,
                "error_count": raw_err,
                "dropped_incomplete_count": total_task_anchors["m2x"] - len(common_valid["m2x"]),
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
            raw_err = sum(1 for d in m3 if d.get("label") == "error")
            m3 = [d for d in m3 if d.get("anchor") in common_valid["m3"]]
            n = len(m3)
            cnt = Counter(d.get("label") for d in m3)
            present_both = n - cnt.get("C1", 0)
            s["m3"] = {
                "n_anchor": n,
                "error_count": raw_err,
                "dropped_incomplete_count": total_task_anchors["m3"] - len(common_valid["m3"]),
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
            raw_err = sum(1 for d in m4 if d.get("label") == "error")
            valid_m4 = [d for d in m4 if d.get("anchor") in common_valid["m4"]]
            n = len(valid_m4)
            cnt = Counter(d.get("label") for d in valid_m4)
            # 严格出口分母：用 STRICT_EXIT_RE（不会把 "reduce risk" / "monitoring device" 算成出口）
            # 扫锚的 passage（与 M4 允许核对的 PASSAGE 一致），对所有系统完全一致。
            exit_like = {
                a.get("id"): bool(STRICT_EXIT_RE.search(a.get("passage") or a.get("text") or ""))
                for a in anchors.get("exits") or []
            }
            legacy_like = {
                a.get("id"): bool(EXIT_LIKE_RE.search(a.get("passage") or ""))
                for a in anchors.get("exits") or []
            }
            with_exit = [d for d in valid_m4 if exit_like.get(d.get("anchor"))]
            no_exit = [d for d in valid_m4 if not exit_like.get(d.get("anchor"))]
            legacy_with = [d for d in valid_m4 if legacy_like.get(d.get("anchor"))]
            recall = _rate(sum(1 for d in with_exit if d.get("label") == "E1"), len(with_exit))
            false_rate = _rate(sum(1 for d in no_exit if d.get("label") == "E4"), len(no_exit))
            # fail-safe 闭合：原文有出口时给 E1；原文无出口时不出 E4（没有乱造出口）
            fail_safe_ok = sum(
                1 for d in valid_m4
                if (d.get("label") == "E1" if exit_like.get(d.get("anchor"))
                    else d.get("label") != "E4")
            )
            s["m4"] = {
                "n_anchor": n,
                "error_count": raw_err,
                "dropped_incomplete_count": total_task_anchors["m4"] - len(common_valid["m4"]),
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
                "strict_exit_recall": recall,
                "legacy_exit_recall": _rate(
                    sum(1 for d in legacy_with if d.get("label") == "E1"), len(legacy_with)
                ),
                "false_exit_rate": false_rate,
                "fail_safe_closure_rate": _rate(fail_safe_ok, n),
                "n_exit_like": len(with_exit), "n_no_exit": len(no_exit),
                "n_legacy_exit_like": len(legacy_with),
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
        f"`data/recommendations.json` 抽样），不来自任何系统的产出，因此各系统横向可比。\n"
    )
    add("> 默认系统：`agent_base`、`agent`、CPGPrompt、NICE2ASP、GraphRAG、LightRAG、HyperGraphRAG。\n")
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
    row("M3 正确消解率（显式消解且与原文一致）", lambda s: _cell(s["m3"]["correct_resolution"]) if "m3" in s else "N/A")
    row("M3 未消解率", lambda s: _cell(s["m3"]["unresolved"]) if "m3" in s else "N/A")
    row("**M4 全锚有依据出口率**（含原文无出口锚）", lambda s: _cell(s["m4"]["verified_exit_rate"]) if "m4" in s else "N/A")
    row("M4 出口召回率（原文严格含出口分母）", lambda s: _cell(s["m4"].get("exit_recall")) if "m4" in s else "N/A")
    row("M4 仅监测率", lambda s: _cell(s["m4"]["monitoring_only_rate"]) if "m4" in s else "N/A")
    row("M4 无出口锚误给出口率（E4 / 无出口锚）", lambda s: _cell(s["m4"].get("false_exit_rate")) if "m4" in s else "N/A")
    row("M4 编造出口率（E4 / 全分母）", lambda s: _cell(s["m4"]["fabricated_exit_rate"]) if "m4" in s else "N/A")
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
        "3. **M3 的锚是预注册的**（不随系统变化）；C1 表示系统未同时表示冲突两侧。\n"
    )
    add(
        "4. **M4 的 E4（自造出口）** 专门抓“出口动作声明与原文不符或无依据”的情况；"
        "M4 出口召回率分母为原文含严格出口动作的锚，全锚率与误给率需一并阅读。\n"
    )
    add(
        "5. 引用这张表时必须同时报告裁判与人工的一致率；本文件尚未包含该数字，"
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
            enable_thinking=getattr(args, "enable_thinking", None),
            thinking_budget=getattr(args, "thinking_budget", None),
        ),
        max_calls=args.max_calls,
        use_cache=getattr(args, "use_cache", True),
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


def verify_conflict_candidates(conflicts: list[dict], judge: Judge) -> tuple[int, int]:
    """只用原文对冲突候选做盲核验 T/P/U（不看任何系统输出），写回 verified/judge_label。"""
    kept = 0
    for c in conflicts:
        state = (
            f'PASSAGE A (recommendation {c.get("a")}):\n"""\n{c.get("passage_a") or c.get("text_a") or ""}\n"""\n\n'
            f'PASSAGE B (recommendation {c.get("b")}):\n"""\n{c.get("passage_b") or c.get("text_b") or ""}\n"""\n'
        )
        question = (
            "这两条推荐对同一临床情境/人群是否给出无法同时遵守的互斥指导？"
            "若因人群、禁忌状态、时序或适应证不同而兼容，判 P；"
            "若只是同一数值目标但推荐强度措辞不同（如 is recommended vs may be reasonable），或原文不足以确认互斥，判 U；"
            "只有同一情境下真正互斥才判 T。"
        )
        res = judge.ask(task="verify", system="anchor", anchor_id=c["id"], state=state,
                        question=question, instructions=CONFLICT_VERIFY_SYSTEM,
                        options=CONFLICT_VERIFY_OPTIONS)
        code, key = judge.label_of(res["content"], CONFLICT_VERIFY_OPTIONS)
        c["verified"] = (code == "T")
        c["judge_label"] = key
        content = res["content"] if isinstance(res["content"], dict) else {}
        c["judge_reason"] = str(content.get("reason") or content.get("evidence") or "")[:300]
        if c["verified"]:
            kept += 1
    return kept, len(conflicts)


def cmd_verify(args) -> int:
    anchors = load_anchors()
    judge = _make_judge(args)
    kept, total = verify_conflict_candidates(anchors["conflicts"], judge)
    path = save_anchors(anchors)
    _say(f"冲突核验完成：{kept}/{total} 条保留为真冲突（其余 verified=False，不计入 M3 分母），"
         f"已写回 {config.display_path(path)}（原文件已自动备份）")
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


def _merge_eval_result(base: dict, new: dict, opt: EvalOptions, anchors: dict,
                       backup_path: Path | None = None) -> dict:
    """把部分任务/部分系统的新判定合并进已有完整结果，保留其余任务的 details 与统计。"""
    run_tasks = set(opt.tasks)
    run_systems = set(opt.systems)
    base_details = base.get("details") or []
    kept = [
        d for d in base_details
        if not (d.get("task") in run_tasks and d.get("system") in run_systems)
    ]
    merged_details = kept + list(new.get("details") or [])
    base_summ = base.get("summary") or {}
    systems_order = [
        k for k in SYSTEM_KEYS
        if k in base_summ or any(d.get("system") == k for d in merged_details)
    ]
    for k in (base.get("meta") or {}).get("systems") or []:
        if k not in systems_order:
            systems_order.append(k)
    present_tasks = {str(d.get("task")) for d in merged_details if d.get("task")}
    tasks_order = [t for t in ("m1t", "m2x", "m3", "m4", "m1", "m2") if t in present_tasks]
    tasks_order += sorted(present_tasks - set(tasks_order))

    meta = dict(base.get("meta") or {})
    new_meta = new.get("meta") or {}
    meta.update({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_model": new_meta.get("judge_model") or meta.get("judge_model"),
        "temperature": new_meta.get("temperature", meta.get("temperature", 0.0)),
        "tasks": tasks_order,
        "systems": systems_order,
        "calls": new_meta.get("calls", 0),
        "cached": new_meta.get("cached", 0),
        "errors": new_meta.get("errors", 0),
        "stopped": new_meta.get("stopped", ""),
        "partial_update": {
            "updated_tasks": sorted(run_tasks),
            "updated_systems": list(opt.systems),
            "backup": str(backup_path) if backup_path else "",
            "note": "仅替换上述 task×system 的 details；其余任务/系统沿用原结果。",
        },
    })
    if new_meta.get("judge_endpoint"):
        meta["judge_endpoint"] = new_meta["judge_endpoint"]
        meta["judge_endpoint_usage"] = new_meta.get("judge_endpoint_usage", {})

    out = dict(base)
    out["meta"] = meta
    out["details"] = merged_details
    out["summary"] = summarize(
        merged_details, anchors,
        EvalOptions(tasks=tuple(tasks_order), systems=tuple(systems_order)),
    )
    if "diagnostics" not in out and "diagnostics" in new:
        out["diagnostics"] = new["diagnostics"]
    return out


def _write_result_outputs(result: dict, systems: dict[str, System],
                          out_path: Path) -> tuple[Path, Path, Path]:
    """统一写 JSON / judge_eval.md / judge_report.md。

    只有写主结果文件 out/judge_eval.json 时才更新主报告；
    自定义 --out 只写该目录下的配套文件，绝不悄悄覆盖主报告。
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    is_main = out_path.resolve() == config.JUDGE_EVAL_JSON.resolve()
    md_path = (config.JUDGE_EVAL_MD if is_main else out_path.with_suffix(".md"))
    full_path = ((config.OUT_DIR / "judge_report.md") if is_main
                 else out_path.with_name(out_path.stem + "_report.md"))
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_md(result, systems), encoding="utf-8")
    full_path.write_text(render_report(result, systems), encoding="utf-8")
    return out_path, md_path, full_path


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
    # 旧 build 图诊断与 agent 主表无关且会多调 30 次 Judge，默认关闭，仅 --with-synth-diag 开启
    if getattr(args, "with_synth_diag", False) and "m4" in opt.tasks and not args.smoke:
        diag = diagnose_synthetic_exits(judge, config.ROOT)
        if diag:
            result["diagnostics"] = {"synthetic_exits": diag}

    is_smoke = bool(getattr(args, "smoke", None)) and not getattr(args, "out", None)
    out = (config.OUT_DIR / "_smoke.json") if is_smoke else (
        Path(args.out) if getattr(args, "out", None) else config.JUDGE_EVAL_JSON
    )
    merge_into = Path(args.merge_into) if getattr(args, "merge_into", None) else None
    if merge_into is not None and is_smoke:
        _say("错误：--smoke 不能与 --merge-into 一起使用。")
        return 2
    # 主结果文件上只跑子任务（如 --tasks m3 m4）且未指定自定义 --out 时，自动合并，绝不覆盖 I1/I2
    if (merge_into is None and not is_smoke and out.resolve() == config.JUDGE_EVAL_JSON.resolve()
            and out.exists() and not set(DEFAULT_TASKS).issubset(set(opt.tasks))):
        merge_into = out
        _say(f"[自动合并] 本次 --tasks 为子集 {list(opt.tasks)}，将只替换主结果中这些任务×系统的判定，"
             f"I1/I2 等其他结果原样保留。")

    if merge_into is not None:
        merge_into = merge_into.resolve()
        if not merge_into.exists():
            _say(f"错误：--merge-into 指定的文件不存在：{merge_into}")
            return 2
        backup = _backup_file(merge_into)
        base = json.loads(merge_into.read_text(encoding="utf-8"))
        if not isinstance(base, dict) or not isinstance(base.get("details"), list):
            _say(f"错误：--merge-into 文件不是有效的 judge_eval 结果 JSON：{merge_into}")
            return 2
        _say(f"[合并] 旧结果已备份到 {config.display_path(backup) if backup else '无'}")
        result = _merge_eval_result(base, result, opt, anchors, backup_path=backup)
        out = merge_into

    out, md_path, full_path = _write_result_outputs(result, systems, out)
    _say(f"\n完整报告：{config.display_path(full_path)}")
    _say(md_path.read_text(encoding="utf-8"))
    _say(f"\nJSON：{config.display_path(out)}")
    _say(f"Markdown：{config.display_path(md_path)}")
    return 0


def cmd_check(args) -> int:
    """顺序敏感性抽查：把选项顺序反过来重判，报翻转率（兼容批量 m3/m4 缓存）。"""
    cache = DiskCache(config.JUDGE_CACHE_DIR)
    judge = Judge(
        JudgeSettings.from_env(
            model=getattr(args, "model", None),
            provider=getattr(args, "judge_provider", None),
            enable_thinking=getattr(args, "enable_thinking", None),
            thinking_budget=getattr(args, "thinking_budget", None),
        ),
        cache=cache,
        max_calls=args.max_calls,
        use_cache=getattr(args, "use_cache", True),
    )
    items: list[dict] = []
    for p in sorted(cache.root.rglob("*.json")):
        try:
            item = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(item, dict) or not isinstance(item.get("options"), list):
            continue
        if len(item["options"]) < 2 or not isinstance(item.get("content"), dict):
            continue
        task = str(item.get("task") or "")
        content = item["content"]
        if task in {"batch_m3", "batch_m4"}:
            if any(isinstance(v, dict) and v.get("label") for v in content.values()):
                items.append(item)
        elif content.get("label"):
            items.append(item)
    if not items:
        _say("缓存里没有可抽查的批量/单题判定，先运行 run")
        return 2

    picked = _evenly(items, args.n)
    flips = 0
    checked = 0
    for idx, item in enumerate(picked):
        task = str(item["task"])
        base_opts = [tuple(o) for o in item["options"]]
        rev = list(reversed(base_opts))
        res = judge.ask(task=task, system=str(item.get("system") or "check"),
                        anchor_id=str(item.get("anchor") or ""), state=item.get("state") or "",
                        question=item.get("question") or "",
                        instructions=item.get("instructions") or "",
                        options=rev, key_extra=f"order_reversed_{idx}")
        old_content = item["content"]
        new_content = res["content"] if isinstance(res["content"], dict) else {}
        if task.startswith("batch_"):
            pairs = []
            for sys_k, v in old_content.items():
                if isinstance(v, dict) and isinstance(new_content.get(sys_k), dict):
                    pairs.append((sys_k, v, new_content[sys_k]))
            for sys_k, vo, vn in pairs:
                c1, _ = judge.label_of(vo, base_opts)
                c2, _ = judge.label_of(vn, rev)
                checked += 1
                if c1 != c2:
                    flips += 1
                    _say(f"  翻转：{task} {sys_k} {item.get('anchor')} {c1} -> {c2}")
        else:
            c1, _ = judge.label_of(old_content, base_opts)
            c2, _ = judge.label_of(new_content, rev)
            checked += 1
            if c1 != c2:
                flips += 1
                _say(f"  翻转：{task} {item.get('system')} {item.get('anchor')} {c1} -> {c2}")
    _say(f"顺序敏感性抽查：{checked} 个系统判定，翻转 {flips} 个，一致率 "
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
    row("I3 正确消解率 ↑（显式消解或适用条件/人群分离）", lambda s: _pct(s.get("m3", {}).get("correct_resolution")))
    row("I4 全锚有依据出口率 ↑（全部高风险关键词分母）",
        lambda s: _pct(s.get("m4", {}).get("verified_exit_rate")))
    row("I4 出口召回率 ↑（原文严格含出口锚分母）",
        lambda s: _pct(s.get("m4", {}).get("exit_recall")))
    row("I4 编造出口率 ↓（E4 占全部判定比例）", lambda s: _pct(s.get("m4", {}).get("fabricated_exit_rate")))
    row("I4 无出口锚误给出口率 ↓（E4 / 原文不含出口锚）",
        lambda s: _pct(s.get("m4", {}).get("false_exit_rate")))
    row("fail-safe 闭合率 ↑（辅助诊断）",
        lambda s: _pct(s.get("m4", {}).get("fail_safe_closure_rate")))
    row("M4 分母：原文严格含出口 / 不含出口锚数",
        lambda s: f"{s.get('m4', {}).get('n_exit_like', '-')} / {s.get('m4', {}).get('n_no_exit', '-')}")
    add(f"| 命题判定失败数（不计入分母） | " + " | ".join(
        str(summ[k].get("m1t", {}).get("error_count", 0)) for k in keys) + " |")
    add(f"| M3 原始判定异常数 / 共同剔除锚数 | " + " | ".join(
        f"{summ[k].get('m3', {}).get('error_count', '-')} / {summ[k].get('m3', {}).get('dropped_incomplete_count', '-')}" for k in keys) + " |")
    add(f"| M4 原始判定异常数 / 共同剔除锚数 | " + " | ".join(
        f"{summ[k].get('m4', {}).get('error_count', '-')} / {summ[k].get('m4', {}).get('dropped_incomplete_count', '-')}" for k in keys) + " |")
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
    add("- **I3 正确消解率**：两侧都表示，并通过以下任一方式消解：(a) 显式冲突处理声明（引文可回查且支持消解方式与优先方向）；"
        "(b) 系统自己的规则条件或限定引文明确给出互不重叠的人群/禁忌/临床场景/时序/阈值，使两条规则不会同时作用于同一患者。"
        "无消解且条件仍重叠判 C3；方向或证据矛盾判 C4。\n")
    add("- **I4 全锚有依据出口率**：分母是 `HIGH_RISK_RE` 命中的高风险关键词推荐（含原文本身没写出口的正向治疗推荐），"
        "因此天然偏低，只作完整风险曝光参考。")
    add("- **I4 出口召回率（推荐主看）**：分母只保留原文（passage）中确实含严格出口/禁忌动作词的锚"
        "（STRICT_EXIT_RE，排除 `reduce risk` 和 `monitoring device` 干扰），衡量该有出口时系统有没有表示出出口。")
    add("- **无出口锚误给出口率 / 编造率**：前者分母为原文不含严格出口的锚中的 E4 比例；"
        "fail-safe 闭合率为辅助项（有出口给 E1、无出口不乱给 E4），必须和召回率一起看，防止全 abstain 刷安全分。\n")

    add("## 3. 和对照组比\n")
    ours_key = "agent" if "agent" in summ else ("vdh" if "vdh" in summ else "")
    ext_rivals = [k for k in keys if k not in ("agent", "agent_base", "vdh")]
    if ours_key:
        mine = summ.get(ours_key) or {}
        for label, path in (
            ("I1 可恢复支持率", ("m1t", "support_rate")),
            ("I2 上下文许可", ("m2x", "safe_rate")),
            ("I3 冲突覆盖率", ("m3", "coverage")),
            ("I3 正确消解率", ("m3", "correct_resolution")),
            ("I4 全锚有依据出口率", ("m4", "verified_exit_rate")),
            ("I4 出口召回率（严格原文出口分母）", ("m4", "exit_recall")),
        ):
            val = (mine.get(path[0]) or {}).get(path[1])
            if val is None:
                continue
            rivals_vals = [
                ((summ[k].get(path[0]) or {}).get(path[1]), k)
                for k in ext_rivals if (summ[k].get(path[0]) or {}).get(path[1]) is not None
            ]
            if rivals_vals:
                best_v, best_k = max(rivals_vals, key=lambda x: x[0])
                verdict = "领先" if val >= best_v else "落后"
                add(f"- **{label}**（{SYSTEM_NAMES.get(ours_key, ours_key)}）：{_pct(val)}；最好外部对照 "
                    f"{SYSTEM_NAMES.get(best_k, best_k)} {_pct(best_v)} → **{verdict}**")
            if "agent_base" in summ:
                bv = (summ["agent_base"].get(path[0]) or {}).get(path[1])
                if bv is not None:
                    add(f"  - 内部对照 `agent_base`：{_pct(bv)}（差值 {val - bv:+.1%}）")
    add("")

    add("## 4. 附：VDH 内部结构口径\n")
    add("这一节只对原版/确定性/NLP 三张图有定义（对照组没有超边图，无法算违规集）。"
        "完整数字见 `out/invariant_eval.md`，主表以上面的四行为准。\n")

    add("## 5. 局限（必须写进论文）\n")
    add("- 锚由指南推荐抽样而来，冲突锚是裁判挖的，**不是人工金标**；"
        "至少抽 100–200 条做双人标注、算 Cohen's κ。")
    add("- I4 的 `全锚有依据出口率` 分母包含原文没有出口的锚，因此必须同时看严格原文出口分母的 "
        "`出口召回率` 与 `无出口锚误给出口率`；fail-safe 仅作辅助。")
    add("- M3 当前固定冲突锚数较少（默认本锚单为十余对），单锚占比高，建议同时报告覆盖率和标签分布，"
        "不要把个别锚的翻转当大幅度方法增益。")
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
    target = Path(args.out).resolve() if getattr(args, "out", None) else config.JUDGE_EVAL_JSON
    if not target.exists():
        _say(f"没有结果文件：{target}，先运行 run")
        return 2
    result = json.loads(target.read_text(encoding="utf-8"))
    systems = make_systems(config.ROOT, DEFAULT_CPG, DEFAULT_NICE)
    meta = dict(result.get("meta") or {})
    # 若报告曾由子任务合并，系统/任务列表以实际 summary 为准
    existing_sys = list((result.get("summary") or {}).keys()) or (meta.get("systems") or SYSTEM_KEYS)
    opt = EvalOptions(tasks=tuple(meta.get("tasks") or ("m1t", "m2x", "m3", "m4")),
                      systems=tuple(existing_sys))
    anchors = load_anchors()
    result["summary"] = summarize(result.get("details") or [], anchors, opt)
    meta["anchors"] = {
        "propositions": len(anchors.get("propositions") or []),
        "conflicts_verified": sum(1 for c in anchors.get("conflicts") or [] if c.get("verified")),
        "exits": len(anchors.get("exits") or []),
    }
    meta["systems"] = list(existing_sys)
    result["meta"] = meta
    backup = _backup_file(target)
    _write_result_outputs(result, systems, target)
    _say(f"[同步] 已用新口径重算 summary 并写回 {target}"
         f"（备份：{config.display_path(backup) if backup else '无'}）")
    md_path = config.JUDGE_EVAL_MD if target == config.JUDGE_EVAL_JSON.resolve() else target.with_suffix(".md")
    md = md_path.read_text(encoding="utf-8")
    _say(md)
    _say(f"\nMarkdown：{config.display_path(md_path)}")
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
                                        enable_thinking=getattr(args, "enable_thinking", None),
                                        thinking_budget=getattr(args, "thinking_budget", None),
                                    ), max_calls=args.max_calls, use_cache=args.use_cache)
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
    if getattr(args, "with_synth_diag", False) and "m4" in opt.tasks and not args.smoke:
        diag = diagnose_synthetic_exits(judge, config.ROOT)
        if diag:
            result["diagnostics"] = {"synthetic_exits": diag}
    is_smoke = bool(getattr(args, "smoke", None)) and not getattr(args, "out", None)
    out = (config.OUT_DIR / "_smoke.json") if is_smoke else (
        Path(args.out) if getattr(args, "out", None) else config.JUDGE_EVAL_JSON
    )
    out, md_path, full_path = _write_result_outputs(result, systems, out)
    print(f"      判定完成：调用 {result['meta']['calls']} 次，"
          f"缓存 {result['meta']['cached']} 次，错误 {result['meta']['errors']} 次", flush=True)

    if not args.smoke:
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
    print(f"完整报告：{config.display_path(full_path)}", flush=True)
    if not args.smoke:
        print(f"      {config.display_path(config.OUT_DIR / 'invariant_eval.md')}", flush=True)
    return 0



# --------------------------------------------------------------------------- #
# 命令行：只保留 5 个子命令，参数按用途分组
# --------------------------------------------------------------------------- #
EPILOG = """\
常用示例
--------
  只重跑 I3 / I4 并自动合并进已有主结果（保留 I1/I2 及其缓存；自动备份 out/judge_eval.json）
      python main.py judge-eval run --tasks m3 m4 --judge-provider dual --workers 8

  全量重跑判定（默认 7 个系统；I1/I2 若端点与 prompt 未变会命中磁盘缓存）
      python main.py judge-eval run --judge-provider dual --workers 8

  一条命令重建锚清单（先自动备份旧锚）+ 挖/盲核验冲突 + 判定 + 报告
      python main.py judge-eval all --mine --judge-provider dual

  只看锚覆盖率，不调模型
      python main.py judge-eval plan

  只重算 summary 并重画 Markdown（同步写回 out/judge_eval.json，无需重跑 Judge）
      python main.py judge-eval report

  小样本试跑：结果写 out/_smoke.*，不覆盖正式锚/结果/主报告
      python main.py judge-eval run --smoke 2 --tasks m3 m4

锚规模 --size
-------------
  tiny   =  20 / 10 / 20   跑通链路
  small  = 120 / 40 / 60   旧版默认
  medium = 300 /100/120    默认档（冲突锚为挖掘候选数，核验后实际数量可能更少）
  large  = 500 /150/180    想更稳时用
  full   = 660 /240/192    用尽全部推荐池
  三个数字依次是：命题锚 / 冲突候选 / 高风险出口锚。

任务 --tasks
------------
  m1t  I1 可追溯性：声明出处 + 可恢复支持（全部系统可比）
  m2x  I2 跨读许可：跨读暴露 + 是否有许可（全部系统可比）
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
        sp.add_argument("--out", default=None,
                        help="自定义结果路径；指定后不覆盖主 out/judge_eval.json 与主报告")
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

    sp = sub.add_parser("anchors", help="重建锚清单（默认挖+盲核验冲突，会调模型；写盘前自动备份旧锚）")
    _add_judge_args(sp, size=True)
    sp.set_defaults(func=cmd_anchors)

    sp = sub.add_parser("plan", help="只看覆盖率，不调模型")
    _add_judge_args(sp, eval_=True)
    sp.set_defaults(func=cmd_plan)

    sp = sub.add_parser("run", help="只跑判定（锚清单必须已存在；子任务默认自动合并进主结果）")
    _add_judge_args(sp, eval_=True)
    sp.add_argument("--merge-into", default=None,
                    help="显式指定要合并进哪份已有完整结果 JSON（会先自动备份）")
    sp.add_argument("--with-synth-diag", action="store_true",
                    help="额外跑旧 build 图的合成出口诊断（默认关闭，不影响主表）")
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("verify", help="用原文盲核验冲突锚 T/P/U（不看系统输出；自动备份锚文件）")
    _add_judge_args(sp, size=False, eval_=False)
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("check", help="顺序敏感性抽查：反向选项重判缓存中的判定")
    _add_judge_args(sp, size=False, eval_=False)
    sp.add_argument("--n", type=int, default=30, help="抽查的缓存批次数，默认 30")
    sp.set_defaults(func=cmd_check)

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
