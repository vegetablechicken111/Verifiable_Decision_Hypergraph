# -*- coding: utf-8 -*-
"""整体评估：用四条不变量（I1-I4）横向对比三个知识抽取项目。

三个项目
--------
* **VDH**（本项目）：`D:\\hypergraph专家系统`，产物是带字符级引文偏移的超边超图。
* **CPGPrompt**：`D:\\CPGPrompt`，产物是决策树（节点 = 条件 + 动作文本）。
* **NICE2ASP**：`D:\\NICE2ASP`，产物是 ASP 规则（`offer(...) :- have(...)`），
  每条规则带 ``% [AF-R001]`` 形式的推荐编号注释。

评估基准
--------
取本项目定义的四条不变量：

* **I1 证据可追溯**：知识单元能否回溯到指南原文。
* **I2 上下文合法性**：跨域读取是否有桥接或许可。
* **I3 冲突可消解**：同一决策的相反取值能否用人群/优先级/时间性消解。
* **I4 安全出口**：高风险动作是否有转诊/停药/复评出口。

呈现方式
--------
分两层，避免把“近似值”和“严格值”混在一起误导：

1. **第一层 通用指标**：三个项目都能算的规模、追溯、冲突、安全概况。
2. **第二层 严格不变量**：本项目用官方 `out/invariants.json` 的精确值；
   对照组只能给近似值，表格里会标 `~` 并在脚注说明近似口径。

重要限制
--------
本项目的 I1 校验到**字符偏移**（`text[start:end]` 必须与引文一致）；
两个对照组只能做到**词元重叠近似**（CPGPrompt）或**推荐编号回溯**（NICE2ASP）。
因此第二层表里对照组的数字**不可与本项目数字直接比较**，只能看趋势。

用法
----
    python 整体评估.py
    python 整体评估.py --cpgprompt D:\\CPGPrompt --nice2asp D:\\NICE2ASP
    python 整体评估.py --json out/overall_evaluation.json --md out/overall_evaluation.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEFAULT_CPG = Path(r"D:\CPGPrompt")
DEFAULT_NICE = Path(r"D:\NICE2ASP")

TOKEN_RE = re.compile(r"[a-z0-9]+")

# 高风险动作关键词（用于近似判断 I4）。只是启发式，不是临床判断。
HIGH_RISK_WORDS = (
    "ablation", "surgery", "surgical", "implant", "device", "anticoagul", "thrombolys",
    "pci", "stent", "bypass", "transplant", "cardioversion", "dialysis", "biopsy",
)
# 出口关键词（转诊 / 复评 / 停药 / 监测）
EXIT_WORDS = (
    "refer", "referral", "consult", "specialist", "follow-up", "follow up",
    "monitor", "reassess", "re-evaluat", "discontinu", "withhold", "hold",
)
# 否定/不推荐关键词
NEGATIVE_WORDS = ("not recommended", "should not", "do not", "is not", "contraindicat", "avoid", "no benefit", "harm")


def _tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall((text or "").lower()))


def _overlap_ratio(needle: str, hay_tokens: set[str]) -> float:
    """needle 的词元有多大比例出现在 hay 里。"""
    nt = _tokens(needle)
    if not nt:
        return 0.0
    return len(nt & hay_tokens) / len(nt)


def _is_negative(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in NEGATIVE_WORDS)


def _is_high_risk(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in HIGH_RISK_WORDS)


def _has_exit(text: str) -> bool:
    t = (text or "").lower()
    return any(w in t for w in EXIT_WORDS)


def _pct(x: float | None) -> str:
    return "N/A" if x is None else f"{x * 100:.2f}%"


def _num(x) -> str:
    return "N/A" if x is None else f"{x:,}"


# --------------------------------------------------------------------------- #
# 结果结构
# --------------------------------------------------------------------------- #
@dataclass
class ProjectResult:
    name: str
    fmt: str = ""                     # 知识表示形式
    units: int = 0                    # 知识单元数
    covered_recs: int | None = None   # 覆盖的指南推荐数
    total_recs: int | None = None     # 指南推荐总数
    heads: int | None = None          # 不同结论数
    mean_tail: float | None = None    # 平均前件数
    trace_level: str = ""             # 溯源层级
    trace_rate: float | None = None   # 可追溯率（各自口径）
    conflict_pairs: int | None = None
    resolvable_rate: float | None = None
    high_risk: int | None = None
    exit_covered: float | None = None
    notes: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "format": self.fmt,
            "units": self.units,
            "covered_recommendations": self.covered_recs,
            "total_recommendations": self.total_recs,
            "distinct_heads": self.heads,
            "mean_tail": self.mean_tail,
            "trace_level": self.trace_level,
            "trace_rate": self.trace_rate,
            "conflict_pairs": self.conflict_pairs,
            "resolvable_rate": self.resolvable_rate,
            "high_risk_units": self.high_risk,
            "safe_exit_coverage": self.exit_covered,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# 1. 本项目 VDH
# --------------------------------------------------------------------------- #
def eval_vdh(root: Path = ROOT) -> ProjectResult:
    graph_path = root / "data" / "hypergraph.json"
    inv_path = root / "out" / "invariants.json"
    rec_path = root / "data" / "recommendations.json"

    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    inv = json.loads(inv_path.read_text(encoding="utf-8"))
    edges = graph["hyperedges"]
    meta = graph["meta"]

    recs = json.loads(rec_path.read_text(encoding="utf-8"))
    total_recs = recs["count"] if isinstance(recs, dict) else len(recs)

    heads = {e["head"]["var"] for e in edges}
    mean_tail = sum(len(e["tail"]) for e in edges) / len(edges) if edges else 0.0

    i1 = inv["I1_evidence_closure"]
    i3 = inv["I3_conflict_resolvability"]
    i4 = inv["I4_safe_exit"]
    cov = inv.get("coverage") or {}

    result = ProjectResult(
        name="VDH（本项目）",
        fmt="有向超边（tail/head/guard/引文偏移）",
        units=len(edges),
        # 覆盖率必须用 invariants 里的推荐级口径：
        # meta.extracted 是“超边数”，一条推荐可能产出多条超边，直接相加会超过 660。
        covered_recs=cov.get("covered", total_recs),
        total_recs=cov.get("recommendations", total_recs),
        heads=len(heads),
        mean_tail=round(mean_tail, 3),
        trace_level="字符偏移",
        trace_rate=i1["closure_rate"],
        conflict_pairs=i3["candidate_pairs"],
        resolvable_rate=i3["resolvability_rate"],
        high_risk=i4["high_risk_rules"],
        exit_covered=i4["coverage_rate"],
    )
    result.raw = {
        "graph_id": meta.get("graph_id"),
        "by_origin": meta.get("by_origin"),
        "I1": {k: i1[k] for k in ("rules", "rules_closed", "closure_rate", "offsets_verified", "offsets_checked")},
        "I2": {k: inv["I2_context_legality"][k] for k in ("total_cross_domain_reads", "audited_reads", "legality_rate")},
        "I3": {k: i3[k] for k in ("candidate_pairs", "resolved", "resolvability_rate")},
        "I4": {k: i4[k] for k in ("high_risk_rules", "covered", "coverage_rate", "extracted_coverage_rate")},
        "necessity_rate": inv["counterfactual_necessity"]["necessity_rate"],
    }
    result.notes.append("I1 用官方 invariants.json，校验到字符偏移级。")
    return result


# --------------------------------------------------------------------------- #
# 2. CPGPrompt（决策树）
# --------------------------------------------------------------------------- #
def _load_guideline_tokens(root: Path) -> dict[str, set[str]]:
    """按书名构建指南原文的词元集合，用于和动作文本做重叠匹配。"""
    mapping = {
        "AF": "Atrial_Fibrillation",
        "HF": "Heart_Failure",
        "HTN": "Hypertension",
        "CAD": "Coronary_Artery_Disease",
    }
    parsed = root / "parsed_guidelines"
    out: dict[str, set[str]] = {}
    for short, folder in mapping.items():
        tokens: set[str] = set()
        for md in (parsed / folder).glob("*.md"):
            tokens |= _tokens(md.read_text(encoding="utf-8", errors="replace"))
        out[short] = tokens
    return out


def eval_cpgprompt(root: Path = DEFAULT_CPG, guideline_root: Path = ROOT) -> ProjectResult:
    tree_path = root / "cardiovascular_decision_trees.json"
    data = json.loads(tree_path.read_text(encoding="utf-8"))
    trees = data.get("trees") or {}

    corpus = _load_guideline_tokens(guideline_root)

    nodes_total = 0
    traced = 0
    actions: list[tuple[str, str, str]] = []  # (book, node_name, action)
    for book, tree in trees.items():
        for node in tree.get("nodes") or []:
            action = str(node.get("yes_action") or "").strip()
            if not action:
                continue
            nodes_total += 1
            # 去掉 "(COR 2b, LOE B-NR)" 这类标注再比对
            body = re.sub(r"\(COR[^)]*\)", "", action).strip()
            tokens = corpus.get(book, set())
            if tokens and _overlap_ratio(body, tokens) >= 0.6:
                traced += 1
            actions.append((book, str(node.get("name") or ""), action))

    # 冲突：决策树没有结构化的“决策变量”，只有条件名 + 动作文本，
    # 无法可靠判断“同一决策的相反取值”。这里不做近似，直接标 N/A，
    # 比编一个 0 或 100% 更诚实。
    conflict_pairs = None
    resolved_rate = None

    # 安全出口近似：高风险动作里含出口词的比例
    high_risk = 0
    exit_ok = 0
    for _book, _name, action in actions:
        if not _is_high_risk(action):
            continue
        high_risk += 1
        if _has_exit(action):
            exit_ok += 1

    result = ProjectResult(
        name="CPGPrompt",
        fmt="决策树节点（条件 → 动作文本）",
        units=nodes_total,
        covered_recs=None,
        total_recs=None,
        heads=len({a for _b, _n, a in actions}),
        mean_tail=1.0,  # 每个节点只有一个条件分支
        trace_level="动作文本（词元重叠近似）",
        trace_rate=(traced / nodes_total) if nodes_total else None,
        conflict_pairs=conflict_pairs,
        resolvable_rate=resolved_rate,
        high_risk=high_risk,
        exit_covered=(exit_ok / high_risk) if high_risk else None,
    )
    result.raw = {"books": list(trees), "traced_nodes": traced, "nodes": nodes_total}
    result.notes.append(
        "I1 为词元重叠近似：动作文本去掉 COR 标注后，与对应指南全文的词元重叠 ≥60% 记为可追溯。"
        "没有字符偏移，比本项目的严格校验宽松得多。"
    )
    result.notes.append("I2 不适用：决策树没有变量域和跨域读取的概念。")
    result.notes.append(
        "I3 不适用：决策树只有“条件名 + 动作文本”，没有结构化的决策变量，"
        "无法可靠判断“同一决策的相反取值”，因此不报冲突数，避免编造一个 0 或 100%。"
    )
    result.notes.append("I4 为近似：按关键词判断高风险动作与转诊/复评出口，不是结构化守卫；可能低估，因为出口可能是单独的节点。")
    return result


# --------------------------------------------------------------------------- #
# 3. NICE2ASP（ASP 规则）
# --------------------------------------------------------------------------- #
def _parse_asp_head(rule: str) -> str:
    """取规则头部，形如 ``{offer("a"), perform("b")}`` 或 ``offer("a")``。"""
    if ":-" not in rule:
        return ""
    head = rule.split(":-", 1)[0].strip()
    return head


def _asp_body(rule: str) -> str:
    """取规则体（``:-`` 之后），去掉行尾注释。"""
    if ":-" not in rule:
        return ""
    body = rule.split(":-", 1)[1]
    body = body.split("%")[0]
    return body.strip().rstrip(".")


def _asp_bodies_mutex(a: str, b: str) -> bool:
    """判断两条规则体是否互斥（人群不同）。

    只看最典型的一种互斥：一个要求 ``have("x")``，另一个要求
    ``not have("x")``。这是 ASP 里表达“不同人群”的标准写法，
    比“规则体字符串不同”可靠得多。
    """
    def split(body: str) -> tuple[set[str], set[str]]:
        pos = set(re.findall(r'(?<!not )\bhave\("([^"]+)"\)', body))
        neg = set(re.findall(r'not\s+have\("([^"]+)"\)', body))
        return pos, neg

    a_pos, a_neg = split(a)
    b_pos, b_neg = split(b)
    return bool((a_pos & b_neg) or (a_neg & b_pos))


def eval_nice2asp(root: Path = DEFAULT_NICE, guideline_root: Path = ROOT) -> ProjectResult:
    unit_path = root / "output_files" / "CV" / "1" / "unit_results.json"
    data = json.loads(unit_path.read_text(encoding="utf-8"))
    units = data.get("units") or {}

    recs_path = guideline_root / "data" / "recommendations.json"
    rec_ids: set[str] = set()
    if recs_path.exists():
        recs = json.loads(recs_path.read_text(encoding="utf-8"))
        items = recs["recommendations"] if isinstance(recs, dict) else recs
        rec_ids = {r["id"] for r in items}
    total_recs = len(rec_ids) or None

    rules: list[str] = []
    traced = 0
    covered_ids: set[str] = set()
    for unit in units.values():
        for rule in (unit.get("rules") or {}).get("rules") or []:
            rule = str(rule).strip()
            if not rule:
                continue
            rules.append(rule)
            m = re.search(r"%\s*\[([A-Z]{2,4}-R\d+)\]", rule)
            if m and (not rec_ids or m.group(1) in rec_ids):
                traced += 1
                covered_ids.add(m.group(1))

    # 冲突近似：同一头部谓词、不同规则体
    by_head: dict[str, list[str]] = {}
    for rule in rules:
        head = _parse_asp_head(rule)
        if head:
            by_head.setdefault(head, []).append(rule)

    conflict_pairs = 0
    resolved = 0
    for _head, group in by_head.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a_body = _asp_body(group[i])
                b_body = _asp_body(group[j])
                # 只在两条规则对同一头部给出不同规则体时才算候选冲突
                if a_body == b_body:
                    continue
                conflict_pairs += 1
                # 可消解 = 规则体互斥（一个 have("x")、一个 not have("x")）
                if _asp_bodies_mutex(a_body, b_body):
                    resolved += 1

    # 安全出口近似：高风险动作的规则是否有对应出口规则
    high_risk_rules = [r for r in rules if _is_high_risk(_parse_asp_head(r))]
    exit_rules = [r for r in rules if _has_exit(r)]
    high_risk = len(high_risk_rules)
    exit_covered = None
    if high_risk:
        covered = 0
        for r in high_risk_rules:
            # 同一 unit 内存在出口规则即算有出口（粗粒度）
            unit_id = next((u for u, v in units.items()
                            if r in (v.get("rules") or {}).get("rules", [])), None)
            unit_rules = (units.get(unit_id, {}).get("rules") or {}).get("rules", [])
            if any(_has_exit(x) for x in unit_rules):
                covered += 1
        exit_covered = covered / high_risk

    result = ProjectResult(
        name="NICE2ASP",
        fmt="ASP 规则（answer set programming）",
        units=len(rules),
        covered_recs=len(covered_ids) or None,
        total_recs=total_recs,
        heads=len(by_head),
        mean_tail=None,  # 规则体是谓词合取，长度分布见 raw
        trace_level="推荐编号（% [AF-Rxxx] 注释）",
        trace_rate=(traced / len(rules)) if rules else None,
        conflict_pairs=conflict_pairs,
        resolvable_rate=(resolved / conflict_pairs) if conflict_pairs else None,
        high_risk=high_risk,
        exit_covered=exit_covered,
    )
    body_lengths = [len(r.split(":-", 1)[1].split(",")) for r in rules if ":-" in r]
    result.raw = {
        "units": len(units),
        "rules": len(rules),
        "exit_rules": len(exit_rules),
        "mean_body_atoms": round(sum(body_lengths) / len(body_lengths), 2) if body_lengths else None,
    }
    result.mean_tail = result.raw["mean_body_atoms"]
    result.notes.append(
        "I1 为推荐级回溯：规则带 ``% [AF-Rxxx]`` 注释且编号能在 recommendations.json 里找到，"
        "记为可追溯；没有字符偏移。"
    )
    result.notes.append("I2 不适用：ASP 规则没有变量域和跨域读取的概念。")
    result.notes.append(
        "I3 为近似：同一头部谓词的不同规则构成候选冲突；只有规则体互斥"
        "（一个 `have(\"x\")`、一个 `not have(\"x\")`）才算可消解。"
        "比本项目的判定窄，可能低估可消解率。"
    )
    result.notes.append("I4 为近似：按谓词名含高风险动词判断，同一 unit 内存在转诊/监测规则即算有出口。")
    return result


# --------------------------------------------------------------------------- #
# 表格渲染
# --------------------------------------------------------------------------- #
def render(results: list[ProjectResult], vdh_raw: dict) -> str:
    lines: list[str] = []
    add = lines.append

    add("# 三个知识抽取项目的整体评估\n")
    add(
        "评估基准取自本项目的四条不变量（I1 证据可追溯 / I2 上下文合法性 / "
        "I3 冲突可消解 / I4 安全出口）。\n"
    )

    # ------------------------------ 第一层 ------------------------------
    add("## 第一层：通用指标（三项目都能算）\n")
    add("| 指标 | " + " | ".join(r.name for r in results) + " |")
    add("|---|" + "---|" * len(results))

    def row(label: str, fn) -> None:
        add(f"| {label} | " + " | ".join(fn(r) for r in results) + " |")

    row("知识表示形式", lambda r: r.fmt)
    row("知识单元数", lambda r: _num(r.units))
    row("不同结论数", lambda r: _num(r.heads))
    row("平均前件/条件数", lambda r: "N/A" if r.mean_tail is None else f"{r.mean_tail:.2f}")
    row("覆盖推荐数", lambda r: _num(r.covered_recs))
    row("覆盖推荐比例", lambda r: _pct(r.covered_recs / r.total_recs)
        if r.covered_recs and r.total_recs else "N/A")
    row("溯源层级", lambda r: r.trace_level)
    row("可追溯率（各自口径 ⚠）", lambda r: _pct(r.trace_rate))
    row("检测到的冲突对", lambda r: _num(r.conflict_pairs))
    row("冲突可消解率（近似）", lambda r: _pct(r.resolvable_rate))
    row("高风险知识单元", lambda r: _num(r.high_risk))
    row("安全出口覆盖率（近似）", lambda r: _pct(r.exit_covered))
    add("")
    add(
        "> ⚠ **可追溯率这一行的三个数字口径完全不同**（字符偏移 / 词元重叠 / 推荐编号），"
        "**不可横向比较**；它只说明“各自做到了什么粒度”，不代表谁抽得更准。\n"
    )

    # ------------------------------ 第二层 ------------------------------
    add("## 第二层：四条不变量的严格值 vs 近似值\n")
    add(
        "> **重要**：本项目的数字来自 `out/invariants.json` 的确定性校验；"
        "两个对照组只有近似值（口径见脚注）。**两列不能直接比较**，只能看趋势。\n"
    )

    i1 = vdh_raw.get("I1", {})
    i3 = vdh_raw.get("I3", {})
    i4 = vdh_raw.get("I4", {})
    i2 = vdh_raw.get("I2", {})

    add("| 不变量 | VDH（严格校验） | CPGPrompt（近似） | NICE2ASP（近似） |")
    add("|---|---|---|---|")
    add(
        f"| **I1 证据可追溯** | {_pct(i1.get('closure_rate'))} "
        f"（{_num(i1.get('rules_closed'))}/{_num(i1.get('rules'))} 条规则，"
        f"字符偏移校验） | ~{_pct(results[1].trace_rate)}（词元重叠） "
        f"| ~{_pct(results[2].trace_rate)}（推荐编号） |"
    )
    add(
        f"| **I2 上下文合法性** | {_pct(i2.get('legality_rate'))} "
        f"（跨域读取 {_num(i2.get('total_cross_domain_reads'))} 次，"
        f"审计 {_num(i2.get('audited_reads'))} 次） | N/A（无变量域概念） | N/A（无变量域概念） |"
    )
    def _approx(rate, pairs) -> str:
        if rate is None:
            return "N/A"
        n = "N/A" if pairs is None else _num(pairs)
        return f"~{_pct(rate)}（{n} 对）"

    add(
        f"| **I3 冲突可消解** | {_pct(i3.get('resolvability_rate'))} "
        f"（{_num(i3.get('candidate_pairs'))} 对） | "
        f"{_approx(results[1].resolvable_rate, results[1].conflict_pairs)} | "
        f"{_approx(results[2].resolvable_rate, results[2].conflict_pairs)} |"
    )
    add(
        f"| **I4 安全出口** | {_pct(i4.get('coverage_rate'))} "
        f"（{_num(i4.get('high_risk_rules'))} 条高风险） | "
        f"{_approx(results[1].exit_covered, results[1].high_risk)} | "
        f"{_approx(results[2].exit_covered, results[2].high_risk)} |"
    )
    add("")

    # ------------------------------ 脚注 ------------------------------
    add("## 脚注：各项目口径与限制\n")
    for r in results:
        add(f"### {r.name}\n")
        for note in r.notes:
            add(f"- {note}")
        add("")

    if vdh_raw.get("by_origin"):
        add("**本项目 知识来源分布**：`" + json.dumps(vdh_raw["by_origin"], ensure_ascii=False) + "`\n")
    if vdh_raw.get("necessity_rate") is not None:
        add(f"**本项目 反事实必要性**：{_pct(vdh_raw['necessity_rate'])}\n")

    add("## 结论提示\n")
    add(
        "1. **规模**：三个项目的知识单元数不在一个量级，但这不是优劣，"
        "只是粒度不同（本项目一条超边 = 一条规则；CPGPrompt 一个节点 = 一个判断分支；"
        "NICE2ASP 一条 ASP 规则 = 一个逻辑蕴含）。\n"
    )
    add(
        "2. **可追溯性**：只有本项目做到了字符偏移级回查；"
        "NICE2ASP 能回溯到推荐编号（推荐级），CPGPrompt 只能靠词元重叠近似。"
        "这是表示层的差异，不是模型能力的差异。\n"
    )
    add(
        "3. **一致性和安全**：本项目的 I3/I4 是结构化判定（前件集合互斥、守卫优先级、风险动作追踪）；"
        "对照组的近似值只能说明“有没有做这件事”，不能说明“做得对不对”。\n"
    )
    add(
        "4. 论文里引用这张表时必须注明：对照组 I1/I3/I4 为近似值，"
        "且本项目与对照组的知识单元粒度不同，不可直接比较绝对数。\n"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    p = argparse.ArgumentParser(description="用四条不变量对比三个知识抽取项目")
    p.add_argument("--cpgprompt", default=str(DEFAULT_CPG), help="CPGPrompt 项目根目录")
    p.add_argument("--nice2asp", default=str(DEFAULT_NICE), help="NICE2ASP 项目根目录")
    p.add_argument("--vdh-root", default=str(ROOT), help="本项目根目录")
    p.add_argument("--json", default=None, help="把结果写成 JSON")
    p.add_argument("--md", default=None, help="把评估表写成 Markdown")
    args = p.parse_args(argv)

    vdh_root = Path(args.vdh_root)
    projects: list[ProjectResult] = []
    problems: list[str] = []

    try:
        vdh = eval_vdh(vdh_root)
        projects.append(vdh)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"VDH 评估失败：{exc}")
        vdh = ProjectResult(name="VDH（本项目）")

    try:
        projects.append(eval_cpgprompt(Path(args.cpgprompt), vdh_root))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"CPGPrompt 评估失败：{exc}")
        projects.append(ProjectResult(name="CPGPrompt"))

    try:
        projects.append(eval_nice2asp(Path(args.nice2asp), vdh_root))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"NICE2ASP 评估失败：{exc}")
        projects.append(ProjectResult(name="NICE2ASP"))

    report = render(projects, vdh.raw)
    print(report)

    if problems:
        print("\n## 评估过程中的问题\n")
        for msg in problems:
            print(f"- {msg}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "projects": [r.to_dict() for r in projects],
                    "vdh_raw": vdh.raw,
                    "problems": problems,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nJSON 已写入：{out}")

    if args.md:
        out = Path(args.md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8")
        print(f"Markdown 已写入：{out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
