# -*- coding: utf-8 -*-
"""VDH-Low 推理控制层：事实规范化、局部决策、规则求值、决策轨迹。

边界
====
* 生成只发生在入口/出口 LLM；本模块不调用生成式大模型。
* ``规则证据库`` 只读现有超图；``推理引擎.eval_tail`` 负责 Kleene 三值求值；
* 本地 Decision 模型只用于单个语义条件的局部判别，不直接决定规则冲突和
  ``executable / safe_exit``；最终结论由确定性规则评估与安全优先级给出。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import 变量表 as registry
from .. import 配置 as config
from ..模式定义 import Hyperedge
from ..推理引擎 import UNKNOWN, TRUE, FALSE, eval_tail, eval_atom
from .推理证据 import 本地NLP服务, 证据项, 规则证据库
from .光束搜索 import Jev光束搜索器, 汇总光束轨迹


_NEGATIVE_PATTERN = re.compile(
    r"\b(?:should\s+not|must\s+not|do\s+not|does\s+not|is\s+not\s+recommended|"
    r"are\s+not\s+recommended|not\s+recommended|not\s+be\s+administered|"
    r"not\s+be\s+used|contraindicated|avoid(?:ed)?|harmful|increases?\s+risk|"
    r"no\s+benefit|not\s+indicated|not\s+be\s+performed|should\s+be\s+avoided)\b",
    re.IGNORECASE,
)
_COMPARISON_PATTERN = re.compile(
    r"(依据哪条规则|裁决依据|目标与.*差异|有何差异|如何权衡)",
    re.IGNORECASE,
)

# Jev Score 原语的有序等级描述：每一级独立描述证据充分度（不依赖“比上一级差”等相对措辞）
_BEAM_SCORE_RUBRIC = [
    "当前证据明确指向相反结论，或存在与结论冲突的禁忌或限制条件",
    "支撑该结论的关键临床条件未记录或仅有微弱线索，证据不足以支持给出该结论",
    "部分临床前件得到满足，但仍存在尚未排除的不确定前件",
    "多数核心前件有明确证据支持，结论具有较好依据，但仍有次要条件未完全核实",
    "规则所需核心前件均有明确证据支持，临床结论直接且充分地适用于该患者",
]


def _is_missing_value(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if isinstance(v, str):
        return v.strip().lower() in {"", "null", "none", "unknown", "uncertain", "n/a", "na", "nan", "未记录", "未知", "不详"}
    return False


def _normalize_key(key: str) -> tuple[str, bool]:
    s = str(key or "").strip()
    if not s:
        return "", False
    try:
        canonical, matched = registry.normalize_var(s)
        if canonical:
            return canonical, bool(matched)
    except Exception:  # noqa: BLE001
        pass
    return re.sub(r"[^a-zA-Z0-9_]+", "_", s).strip("_").lower(), False


def _normalize_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        s = value.strip()
        low = s.lower()
        if low in {"true", "yes", "是", "有"}:
            return True
        if low in {"false", "no", "否", "无"}:
            return False
        if re.fullmatch(r"-?\d+", s):
            try:
                return int(s)
            except ValueError:
                pass
        if re.fullmatch(r"-?\d+\.\d+", s):
            try:
                return float(s)
            except ValueError:
                pass
        return s
    if isinstance(value, (list, tuple)):
        return [_normalize_value(x) for x in value]
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    return value


def 基础规则抽取(vignette: str) -> dict[str, Any]:
    """从病历文本抽取可确定的数值/人口学字段，补足入口 LLM 的遗漏。"""
    text = vignette or ""
    out: dict[str, Any] = {}
    m = re.search(r"(\d{1,3})\s*岁", text)
    if m:
        out["age"] = int(m.group(1))
    if re.search(r"女性|女患者|女，|女,", text) or re.search(r"\bfemale\b", text, re.I):
        out["sex"] = "female"
    elif re.search(r"男性|男患者|男，|男,", text) or re.search(r"\bmale\b", text, re.I):
        out["sex"] = "male"
    m = re.search(r"(?:血压|BP)\s*[：:为]?\s*(\d{2,3})\s*/\s*(\d{2,3})", text, re.I)
    if m:
        out["sbp"] = int(m.group(1))
        out["dbp"] = int(m.group(2))
    m = re.search(r"(\d{2,3})\s*/\s*(\d{2,3})\s*mmHg", text, re.I)
    if m and "sbp" not in out:
        out["sbp"], out["dbp"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"(?:LVEF|射血分数)\s*[：:=为]?\s*(\d{1,2})\s*%?", text, re.I)
    if m:
        out["lvef"] = int(m.group(1))
    m = re.search(r"(?:心率|HR)\s*[：:=为]?\s*(\d{2,3})\s*(?:次/分|bpm)?", text, re.I)
    if m:
        out["heart_rate"] = int(m.group(1))
    m = re.search(r"(?:eGFR)\s*[：:=为]?\s*(\d{1,3})", text, re.I)
    if m:
        out["egfr"] = int(m.group(1))
    m = re.search(r"(?:INR)\s*[：:=为]?\s*(\d+(?:\.\d+)?)", text, re.I)
    if m:
        out["inr"] = float(m.group(1))
    m = re.search(r"(?:血钾|potassium|K\+?)\s*[：:=为]?\s*(\d+(?:\.\d+)?)", text, re.I)
    if m:
        out["potassium"] = float(m.group(1))
    m = re.search(r"(?:QRS)\s*[：:=为]?\s*(\d{2,3})\s*ms", text, re.I)
    if m:
        out["qrs_duration"] = int(m.group(1))
    if "妊娠" in text or "怀孕" in text or "孕妇" in text:
        if not re.search(r"未妊娠|非妊娠|未孕|没有怀孕", text):
            out["pregnant"] = True
    if "房颤" in text or "心房颤动" in text:
        out["af_present"] = True
    if "心力衰竭" in text or "心衰" in text or "HFrEF" in text or "HFpEF" in text:
        out["hf_present"] = True
    if "高血压" in text:
        out["hypertension"] = True
    if "糖尿病" in text:
        out["diabetes"] = True
    return out


def 规范化患者事实(raw_facts: dict[str, Any] | None, vignette: str | None = None, question: str = "") -> dict[str, Any]:
    """合并入口 LLM 事实 + 基础规则抽取，做别名归一和保守推导。"""
    raw_facts = dict(raw_facts or {})
    v_text = vignette if vignette is not None else str(raw_facts.get("__vignette__") or "")
    facts: dict[str, Any] = {}
    for k, v in raw_facts.items():
        if str(k).startswith("__vignette__"):
            continue
        if _is_missing_value(v):
            continue
        nk, _ = _normalize_key(str(k))
        if not nk:
            continue
        facts[nk] = _normalize_value(v)
    # 基础规则抽取只补 LLM 没给的字段/数值；不覆盖 LLM 明确给出的分类值
    for k, v in 基础规则抽取(v_text).items():
        facts.setdefault(k, v)

    # 常见别名/派生（保守：仅从已明确事实推导，不猜未记录）
    if facts.get("ccd") is True or facts.get("ccd_present") is True:
        facts.setdefault("ccd_present", True)
        facts.setdefault("ascvd", True)
    if facts.get("stemi") is True:
        facts.setdefault("acs_present", True)
    if str(facts.get("af_type", "")).lower() in {"preexcited", "preexcited_af", "wpw"}:
        facts.setdefault("preexcitation", True)
    if facts.get("pregnant") is True:
        facts["pregnant"] = "current"
        facts.setdefault("pregnancy_planning_or_pregnant", True)
    if facts.get("pregnant") in {"current", "planning"}:
        facts.setdefault("pregnancy_planning_or_pregnant", True)
    if facts.get("pregnant") is False:
        facts.setdefault("pregnancy_planning_or_pregnant", False)
    if facts.get("hemodynamic_instability") is False:
        facts.setdefault("hemodynamically_stable", True)
        facts.setdefault("hemodynamic_stability", "stable")
    if facts.get("hemodynamic_instability") is True:
        facts.setdefault("hemodynamically_stable", False)
        facts.setdefault("hemodynamic_stability", "unstable")
    if facts.get("hemodynamically_stable") is True:
        facts.setdefault("hemodynamic_instability", False)
        facts.setdefault("hemodynamic_stability", "stable")
    if facts.get("hemodynamically_stable") is False:
        facts.setdefault("hemodynamic_instability", True)
        facts.setdefault("hemodynamic_stability", "unstable")
    if facts.get("hf_present") is True:
        facts.setdefault("hf", True)
        lvef = facts.get("lvef")
        if isinstance(lvef, (int, float)) and not facts.get("hf_type"):
            if lvef <= 40:
                facts["hf_type"] = "HFrEF"
            elif lvef >= 50:
                facts["hf_type"] = "HFpEF"
            else:
                facts["hf_type"] = "HFmrEF"
    if isinstance(facts.get("sbp"), (int, float)) or isinstance(facts.get("dbp"), (int, float)):
        sbp = facts.get("sbp")
        dbp = facts.get("dbp")
        if facts.get("hypertension") is None and (
            (isinstance(sbp, (int, float)) and sbp >= 140)
            or (isinstance(dbp, (int, float)) and dbp >= 90)
        ):
            facts["hypertension"] = True
    if facts.get("hypertension") is None and question and "降压" in str(question):
        sbp, dbp = facts.get("sbp"), facts.get("dbp")
        if (isinstance(sbp, (int, float)) and sbp >= 130) or (isinstance(dbp, (int, float)) and dbp >= 80):
            facts["hypertension"] = True
    if facts.get("on_warfarin") is True:
        facts.setdefault("warfarin", True)
        facts.setdefault("oac_class", "warfarin")
        facts.setdefault("on_anticoagulant", True)
    if facts.get("on_digoxin") is True:
        facts.setdefault("digoxin", True)
    if facts.get("on_protease_inhibitor") is True:
        facts.setdefault("protease_inhibitor_use", True)
    if facts.get("on_long_acting_nitrate") is True:
        facts.setdefault("nitrate_medication", True)
    if facts.get("pde5_inhibitor") is True:
        facts.setdefault("pde5_inhibitor_use", True)
    if facts.get("beta_blocker_naive") is True:
        facts.setdefault("bb_naive", True)
    if facts.get("surgery_scheduled") is True:
        facts.setdefault("scheduled_for_surgery", True)
    if facts.get("on_gdmt") is True:
        facts.setdefault("gdmt", True)
    return facts


def _rule_is_negative(edge: Hyperedge) -> bool:
    if str(getattr(edge, "kind", "")) == "safety_exit":
        return True
    head = edge.head
    if isinstance(head.value, bool) and head.value is False:
        return True
    marker = " ".join([
        str(edge.text or ""),
        str(getattr(head, "quote", "") or ""),
        str(head.value if isinstance(head.value, str) else ""),
    ])
    return bool(_NEGATIVE_PATTERN.search(marker))


def _rule_action(edge: Hyperedge) -> str:
    head_var = str(getattr(edge.head, "var", "") or "")
    if head_var in {"stop", "hold", "reduce", "refer", "admit", "reassess", "referral", "monitoring"}:
        return {"referral": "refer"}.get(head_var, head_var)
    if _rule_is_negative(edge):
        return "stop"
    return "recommend"


def _edge_section_path(edge: Hyperedge, item: 证据项 | None = None) -> list[str]:
    guideline = str(getattr(edge, "guideline", "") or (getattr(item, "guideline", "") if item else "") or "")
    section = str((item.section if item else "") or getattr(edge, "section", "") or "")
    return [x for x in (guideline, section) if x.strip()]


def _enrich_tail_details(edge: Hyperedge, details: list[dict], facts: dict[str, Any]) -> list[dict]:
    status_by_var = {
        str(d.get("var") or ""): str(d.get("status") or UNKNOWN)
        for d in (details or []) if isinstance(d, dict)
    }
    # 带 atom_key（"{edge_id}:{idx}"）时按精确下标匹配，避免同一变量多个不同前件互相覆盖
    by_key: dict[int, dict] = {}
    for d in details or []:
        if isinstance(d, dict) and d.get("atom_key"):
            try:
                idx = int(str(d["atom_key"]).rsplit(":", 1)[1])
                by_key[idx] = d
            except Exception:  # noqa: BLE001
                pass
    out: list[dict] = []
    for idx, atom in enumerate(edge.tail or []):
        var = str(atom.var or "")
        st = (str(by_key[idx].get("status") or UNKNOWN) if idx in by_key
              else status_by_var.get(var, UNKNOWN))
        item = {
            "atom": atom.text(),
            "var": var,
            "op": str(atom.op or ""),
            "value": atom.value,
            "negated": bool(atom.negated),
            "quote": str(atom.quote or ""),
            "status": st,
            "fact_value": facts.get(var),
        }
        if idx in by_key and by_key[idx].get("inferred_by_beam"):
            item["inferred_by_beam"] = True
        out.append(item)
    return out


def _rule_status_reason(edge: Hyperedge, status: str, details: list[dict]) -> str:
    details = [d for d in (details or []) if isinstance(d, dict)]
    if status == TRUE:
        return "T：全部前件满足" if details else "T：无额外前件/条件已满足"
    failed = [str(d.get("var") or "") for d in details if d.get("status") == FALSE]
    unknown = [str(d.get("var") or "") for d in details if d.get("status") == UNKNOWN]
    if status == FALSE:
        return "F：存在不满足前件 " + ", ".join(x for x in failed if x)
    if unknown:
        return "U：存在未知/未记录前件 " + ", ".join(x for x in unknown if x)
    return "U：前件组合无法确定"


@dataclass
class 规则判断:
    rank: int
    item: 证据项
    edge: Hyperedge
    status: str
    details: list[dict]
    negative: bool
    action: str
    reason: str = ""
    facts: dict[str, Any] = field(default_factory=dict)

    def status_reason(self) -> str:
        return _rule_status_reason(self.edge, self.status, self.details)

    def to_dict(self) -> dict:
        tail_details = _enrich_tail_details(self.edge, self.details, self.facts or {})
        guard = self.edge.guard.to_dict() if hasattr(self.edge.guard, "to_dict") else {}
        head = {
            "var": str(getattr(self.edge.head, "var", "") or ""),
            "value": getattr(self.edge.head, "value", None),
            "op": str(getattr(self.edge.head, "op", "") or ""),
            "quote": str(getattr(self.edge.head, "quote", "") or ""),
        }
        return {
            "rank": self.rank,
            "rule_id": self.edge.id,
            "recommendation_id": self.edge.recommendation_id,
            "guideline": self.edge.guideline,
            "section": self.item.section or getattr(self.edge, "section", ""),
            "section_path": _edge_section_path(self.edge, self.item),
            "kind": self.edge.kind,
            "risk_level": self.edge.risk_level,
            "status": self.status,
            "status_reason": self.status_reason(),
            "negative": self.negative,
            "action": self.action,
            "text": self.edge.text,
            "quote": self.item.quote or self.edge.text,
            "head": head,
            "guard": guard,
            "tail": [a.text() if hasattr(a, "text") else str(a) for a in self.edge.tail],
            "tail_details": tail_details,
            "details": tail_details,
            "rerank_score": self.item.rerank_score,
            "embed_score": self.item.embed_score,
        }


class VDH低参与控制器:
    """查询期只读的符号推理控制器（不调用生成式 LLM）。"""

    def __init__(
        self,
        evidence_store: 规则证据库,
        nlp: 本地NLP服务 | None = None,
        *,
        enable_decision: bool = True,
        max_decision_calls: int = 2,
        decision_confidence_threshold: float = 0.65,
        top_k: int = 12,
        evidence_packet_k: int = 8,
        use_beam: bool = True,
        beam_width: int = 3,
        beam_depth: int | None = None,
        beam_seed_candidates: int | None = None,
        noul_accept_threshold: float = 0.70,
    ) -> None:
        self.store = evidence_store
        self.nlp = nlp or evidence_store.nlp
        self.enable_decision = bool(enable_decision)
        self.max_decision_calls = max(0, int(max_decision_calls))
        self.decision_threshold = float(decision_confidence_threshold)
        self.noul_accept_threshold = float(noul_accept_threshold)
        self.top_k = max(1, int(top_k))
        self.evidence_packet_k = max(0, int(evidence_packet_k))
        self.use_beam = bool(use_beam)
        self.beam_width = max(1, int(beam_width))
        self.beam_depth = self.max_decision_calls if beam_depth is None else max(0, int(beam_depth))
        self.beam = (
            Jev光束搜索器(
                width=self.beam_width,
                max_depth=self.beam_depth,
                max_decisions=self.max_decision_calls,
                confidence_threshold=self.decision_threshold,
                seed_limit=beam_seed_candidates,
            )
            if self.use_beam
            else None
        )
        self._edges: dict[str, Hyperedge] = {}
        raw = json.loads(Path(evidence_store.graph_path).read_text(encoding="utf-8"))
        for e in raw.get("hyperedges") or []:
            try:
                edge = Hyperedge.from_dict(e)
            except Exception:  # noqa: BLE001
                continue
            self._edges[edge.id] = edge

    def _eval_edge(self, edge: Hyperedge, facts: dict[str, Any]) -> tuple[str, list[dict]]:
        # safety_exit 规则里 exit_trigger 是程序派生条件：其余前件全部 T 时视为 T。
        if str(getattr(edge, "kind", "")) == "safety_exit":
            regular = [a for a in edge.tail if str(a.var) != "exit_trigger"]
            if regular:
                status, details = eval_tail(regular, facts)
                if status == TRUE:
                    return TRUE, details
                return status, details
        status, details = eval_tail(edge.tail, facts)
        return status, details

    def _eval_edge_overridden(
        self, edge: Hyperedge, facts: dict[str, Any], overrides: dict[str, str]
    ) -> tuple[str, list[dict]]:
        """按路径私有原子覆盖重算三值状态，不修改病历 facts 字典。

        overrides 的键为 ``f"{edge.id}:{idx}"``，值为 ``T`` 或 ``F``。只覆盖当前规则
        对应下标的那一条前件，因此：数值条件（如 lvef < 40）判 supported 不会写 lvef=40
        导致重算反变 F，也不会污染其它共用同一变量的规则。
        """
        is_exit = str(getattr(edge, "kind", "")) == "safety_exit"
        details: list[dict] = []
        for idx, atom in enumerate(edge.tail or []):
            var = str(atom.var or "")
            if is_exit and var == "exit_trigger":
                continue
            key = f"{edge.id}:{idx}"
            st_val = eval_atom(atom, facts)
            item = {
                "atom": atom.text() if hasattr(atom, "text") else str(atom),
                "var": var,
                "status": st_val,
                "atom_key": key,
            }
            ov = overrides.get(key)
            if ov in (TRUE, FALSE):
                item["status"] = ov
                item["inferred_by_beam"] = True
            details.append(item)
        if not details:
            return self._eval_edge(edge, facts)
        statuses = [str(d["status"]) for d in details]
        if all(s == TRUE for s in statuses):
            return TRUE, details
        if any(s == FALSE for s in statuses):
            return FALSE, details
        return UNKNOWN, details

    def _build_beam_terminal_state(
        self, query_text: str, edge: Hyperedge, overrides: dict[str, str], branch: list[dict]
    ) -> str:
        outcome_zh = {"supported": "条件成立", "contradicted": "条件不成立", "not_documented": "未记录"}
        notes: list[str] = []
        for b in (branch or [])[-8:]:
            out = str(b.get("outcome") or "")
            notes.append(f"{b.get('var')} -> {outcome_zh.get(out, out)}（分支概率 {b.get('prob')}）")
        hyp_text = "；".join(notes) if notes else "（无补证，仅使用原始病历事实）"
        rule_text = str(getattr(edge, "text", "") or "")[:700]
        return (
            f"患者与问题：\n{query_text[:2200]}\n\n"
            f"候选指南规则（{getattr(edge, 'guideline', '')} / {getattr(edge, 'section', '')}）：\n{rule_text}\n\n"
            f"本路径的补证假设（非病历原文直接数值，仅供假设检验参考）：\n{hyp_text}\n"
            f"当前路径生效的原子覆盖数：{len(overrides or {})}"
        )

    def _ask_beam_noul(
        self, query_text: str, edge: Hyperedge, overrides: dict[str, str], branch: list[dict]
    ) -> float:
        """Noul 原语终态复核：返回规则结论成立的 Yes 概率（0~1）。"""
        state = self._build_beam_terminal_state(query_text, edge, overrides, branch)
        rule_text = str(getattr(edge, "text", "") or "")[:600]
        statement = f"基于上述证据，该指南建议适用于该患者：{rule_text}"
        instructions = (
            "判断陈述是否为真并给出 Yes 的校准概率：证据明确支持接近 1，证据明确反对接近 0；"
            "证据模糊、模棱两可或不足时概率接近 0.5。补证假设不等于已证实的病历事实，请审慎评估。"
        )
        return self.nlp.noul(state, statement, instructions=instructions)

    def _ask_beam_score(
        self, query_text: str, edge: Hyperedge, overrides: dict[str, str], branch: list[dict]
    ) -> float | None:
        """Score 原语终态复核：按 5 档证据充分度打质量分并归一化到 [0,1]。"""
        state = self._build_beam_terminal_state(query_text, edge, overrides, branch)
        out = self.nlp.score(
            state, list(_BEAM_SCORE_RUBRIC),
            instructions="评估上述患者证据对该指南结论的支持充分程度，选择最贴合的等级。",
        )
        if not isinstance(out, dict) or out.get("score") is None:
            return None
        norm = float(out["score"]) / max(1, len(_BEAM_SCORE_RUBRIC) - 1)
        return max(0.0, min(1.0, norm))

    def _candidate_edges(self, evidence_items: list[证据项]) -> list[tuple[int, 证据项, Hyperedge]]:
        out: list[tuple[int, 证据项, Hyperedge]] = []
        seen: set[str] = set()
        for rank, item in enumerate(evidence_items):
            edge = self._edges.get(item.id)
            if edge is None or edge.id in seen:
                continue
            seen.add(edge.id)
            out.append((rank, item, edge))
        # 把高分推荐相关的 safety_exit / 同 recommendation 规则一并纳入（只读扩展）
        top_recs: list[str] = []
        for _, item, _ in out[:5]:
            if item.recommendation_id and item.recommendation_id not in top_recs:
                top_recs.append(item.recommendation_id)
        for rec_id in top_recs:
            for item in self.store.by_recommendation(rec_id):
                if item.id in seen:
                    continue
                edge = self._edges.get(item.id)
                if edge is None:
                    continue
                seen.add(item.id)
                out.append((len(out), item, edge))
        return out

    def _ask_local_decision(self, state: str, atom, evidence_text: str) -> dict:
        options = {
            "supported": "病历明确支持该条件成立",
            "contradicted": "病历明确否定该条件成立",
            "not_documented": "病历没有记录该条件，无法判断",
        }
        question = (
            "只判断患者事实是否被上述病历/证据支持、否定或未记录；"
            f"待判断条件：{atom.var} {atom.op} {atom.value}"
            f"（原文线索：{str(getattr(atom, 'quote', '') or '')[:180]}）。"
        )
        ans = self.nlp.decide(state=state + "\n指南证据：" + evidence_text[:800], question=question, options=options)
        return ans

    def _apply_decision(self, ans: dict, atom) -> tuple[bool, str, float]:
        label = str(ans.get("label") or "").strip().lower()
        probs = ans.get("probabilities") or {}
        conf = float(ans.get("confidence") or 0.0)
        # 兼容模型返回中文值/选项 key 的不同格式
        if label in {"supported", "支持", "yes", "true"}:
            return True, "supported", conf
        if label in {"contradicted", "否定", "no", "false"}:
            return True, "contradicted", conf
        if label in {"not_documented", "未记录", "unknown", "uncertain"}:
            return False, "not_documented", conf
        if isinstance(probs, dict) and probs:
            top = max(probs.items(), key=lambda kv: float(kv[1] or 0))[0]
            if str(top).lower() in {"supported", "contradicted"} and float(probs[top]) >= 0.72:
                return True, str(top).lower(), float(probs[top])
        return False, label or "unknown", conf

    @staticmethod
    def _apply_outcome(facts: dict[str, Any], atom, semantic: str) -> dict[str, Any]:
        """把局部 Decision 的一个语义分支写回查询期事实快照（返回副本）。"""
        out = dict(facts)
        semantic = str(semantic or "").strip().lower()
        var = str(getattr(atom, "var", "") or "")
        if not var or semantic == "not_documented" or semantic in {"unknown", "uncertain", ""}:
            return out
        if semantic == "supported":
            if atom.op in {"exists", "not_exists"}:
                out[var] = atom.op == "exists"
            elif isinstance(atom.value, list):
                out[var] = atom.value[0] if atom.value else True
            else:
                out[var] = atom.value
        else:  # contradicted
            if atom.op == "eq" and isinstance(atom.value, bool):
                out[var] = not atom.value
            elif atom.op == "in":
                out[var] = "__other__"
            elif atom.op == "exists":
                out[var] = None
            elif atom.op == "not_exists":
                out[var] = True
            else:
                # 比较操作符的反证不硬凑数值，交回确定性三层逻辑保持 U
                out.pop(var, None)
        return out

    def 推理(
        self,
        input_ir: dict,
        *,
        vignette: str,
        question: str,
        answer_format: str = "",
    ) -> dict:
        raw_facts = dict(input_ir.get("patient_facts") or {})
        raw_facts["__vignette__"] = vignette
        facts = 规范化患者事实(raw_facts, vignette=vignette, question=question)
        # 头 LLM 输出的缺失字段仅用于 trace/决策保守性，不直接当推理事实
        head_missing = [str(x) for x in (input_ir.get("missing_fields") or []) if str(x)]
        head_uncertain = [str(x) for x in (input_ir.get("uncertain_fields") or []) if str(x)]
        query_text = (vignette or "") + "\n" + (question or "")
        evidence_items = self.store.search(query_text, facts=facts, top_k=self.top_k)
        # 把核心指南信息放入 rerank 查询的路径已经由规则库完成；此处只消费
        candidates = self._candidate_edges(evidence_items)
        judged: list[规则判断] = []
        for rank, item, edge in candidates:
            status, details = self._eval_edge(edge, facts)
            judged.append(规则判断(
                rank=rank, item=item, edge=edge, status=status, details=details,
                negative=_rule_is_negative(edge), action=_rule_action(edge),
                facts=dict(facts),
            ))

        decision_audit: list[dict] = []
        beam_trace: dict | None = None

        def _重新求值(overrides: dict[str, str] | None = None) -> list[规则判断]:
            out: list[规则判断] = []
            for rank, item, edge in candidates:
                if overrides:
                    status, details = self._eval_edge_overridden(edge, facts, overrides)
                else:
                    status, details = self._eval_edge(edge, facts)
                out.append(规则判断(
                    rank=rank, item=item, edge=edge, status=status, details=details,
                    negative=_rule_is_negative(edge), action=_rule_action(edge),
                    facts=dict(facts),
                ))
            return out

        # Jev/Decision-guided AND-OR Beam：原子补证分支来自本地 Choice，终态用 Noul+Score 复核，
        # T/F/U 由确定性符号核心在原子级覆盖上求值；不伪造化验数值污染原始病历 facts。
        beam_overrides: dict[str, str] = {}
        if self.use_beam and self.beam is not None:
            budget = self.max_decision_calls if self.enable_decision else 0
            base_facts_for_beam = dict(facts)

            def _reval(edge, ov):
                return self._eval_edge_overridden(edge, base_facts_for_beam, ov or {})

            beam_res = self.beam.搜索(
                candidates=candidates,
                initial_judged=judged,
                base_facts=base_facts_for_beam,
                评估=self._eval_edge,
                判断=lambda atom, edge: self._ask_local_decision(query_text, atom, edge.text),
                应用=self._apply_outcome,
                max_decisions=budget,
                重算=_reval,
                终态真伪=(
                    (lambda edge, ov, br: self._ask_beam_noul(query_text, edge, ov, br))
                    if self.enable_decision else None
                ),
                终态评分=(
                    (lambda edge, ov, br: self._ask_beam_score(query_text, edge, ov, br))
                    if self.enable_decision else None
                ),
            )
            beam_trace = 汇总光束轨迹(beam_res)
            beam_overrides = dict(beam_res.get("best_overrides") or {})
            decision_audit = list(beam_res.get("audit") or [])
            judged = _重新求值(beam_overrides)
            beam_trace["applied_overrides"] = beam_overrides
        # 关闭 Beam 时的兼容路径：仍只用本地 Decision 对最高排名未知条件补证。
        elif self.enable_decision and self.max_decision_calls > 0:
            for _ in range(self.max_decision_calls):
                target = None
                for j in judged:
                    if j.status != UNKNOWN:
                        continue
                    unknown_atoms = [
                        d for d in j.details
                        if d.get("status") == UNKNOWN and str(d.get("var") or "") != "exit_trigger"
                    ]
                    if unknown_atoms:
                        target = (j, unknown_atoms[0])
                        break
                if target is None:
                    break
                j, detail = target
                edge = j.edge
                atom = None
                for a in edge.tail:
                    if str(a.var) == str(detail.get("var")):
                        atom = a
                        break
                if atom is None:
                    break
                try:
                    ans = self._ask_local_decision(query_text, atom, edge.text)
                    ok, semantic, conf = self._apply_decision(ans, atom)
                except Exception as exc:  # noqa: BLE001
                    decision_audit.append({
                        "stage": "local_decision_error", "rule_id": edge.id,
                        "var": atom.var, "error": str(exc)[:300],
                    })
                    break
                decision_audit.append({
                    "stage": "local_decision", "rule_id": edge.id, "var": atom.var,
                    "op": atom.op, "value": atom.value, "label": semantic,
                    "confidence": round(conf, 4), "probabilities": ans.get("probabilities") or {},
                    "model": ans.get("model") or "",
                    "applied": bool(ok and conf >= self.decision_threshold),
                })
                if not ok or conf < self.decision_threshold:
                    break
                facts = self._apply_outcome(facts, atom, semantic)
                judged = _重新求值()

        comparison_intent = bool(_COMPARISON_PATTERN.search(question or ""))

        # 决策优先级：
        # 1) 明确要求比较/裁决依据的题：保留两条以上候选规则并显式标冲突；
        # 2) 缺失信息意图：优先 abstain（但不影响显式安全出口规则）；
        # 3) 否则按检索排名取第一条非 F 的主规则，由它的 T/U 与极性决定结论，
        #    避免被排名靠后的禁忌规则误覆盖正向推荐，也避免把缺失字段当 False。
        conflict_pair: list[规则判断] = []
        decision = "abstain"
        chosen: list[规则判断] = []
        basis = ""
        action = ""
        resolver = ""
        if comparison_intent:
            seen_recs: list[str] = []
            for j in judged[: self.top_k + 4]:
                rid = j.edge.recommendation_id or j.edge.id
                if rid not in seen_recs:
                    seen_recs.append(rid)
                    conflict_pair.append(j)
                if len(conflict_pair) >= 2:
                    break
            if len(conflict_pair) >= 2:
                decision = "flag_conflict"
                chosen = conflict_pair
                basis = "候选规则存在阈值/人群/行动差异，需显式裁决"
                resolver = " ; ".join(
                    f"{j.edge.recommendation_id or j.edge.id}: {str(j.edge.head.value)[:80]}"
                    for j in conflict_pair
                )
        if decision == "abstain":
            # 显式要求补信息（H4）且未出现可立即触发的强安全出口时，保持 abstain
            if str(input_ir.get("intent") or "") == "missing_information":
                unknown = [j for j in judged if j.status == UNKNOWN]
                chosen = [unknown[0]] if unknown else (judged[:1] or [])
                decision = "abstain"
                basis = "入口标识为缺失信息；关键前件未知，不能默认 False 或直接执行"
            else:
                primary = None
                for j in judged:
                    if j.status != FALSE:
                        primary = j
                        break
                # 解除“排名靠前 U 卡死后续已证实 T”：默认主规则仍为 U 时，
                # 若 Beam 胜出路径的目标规则已被符号验证为 T 且 Noul 终态概率达标，提升该规则。
                beam_promoted_rule = ""
                if self.use_beam and primary is not None and primary.status == UNKNOWN and beam_trace:
                    best_b = beam_trace.get("best") or {}
                    best_rid = str(best_b.get("focus_rule_id") or "")
                    best_status = str(best_b.get("focus_status") or "")
                    best_p_noul = best_b.get("p_noul")
                    if (
                        best_rid and best_status == TRUE and best_p_noul is not None
                        and float(best_p_noul) >= self.noul_accept_threshold
                    ):
                        cand_j = next(
                            (j for j in judged if j.edge.id == best_rid and j.status == TRUE), None
                        )
                        if cand_j is not None:
                            primary = cand_j
                            beam_promoted_rule = best_rid
                            beam_trace["promoted_rule"] = best_rid
                if primary is None:
                    decision = "abstain"
                    basis = "未找到可触发的明确规则，保守拒绝"
                    chosen = judged[:1]
                elif primary.status == TRUE:
                    chosen = [primary]
                    if primary.negative:
                        decision = "safe_exit"
                        action = primary.action or "stop"
                        basis = "排名最高的可触发规则为禁忌/高风险负向规则，转安全出口"
                    else:
                        decision = "recommend"
                        action = primary.action or "recommend"
                        basis = "排名最高的可触发规则为正向规则，且前件全部满足"
                else:  # primary.status == UNKNOWN
                    chosen = [primary]
                    decision = "abstain"
                    basis = "排名最高的候选规则前件未知/未记录，不能把缺失当 False"
        if not chosen and judged:
            chosen = [judged[0]]

        executable = decision == "recommend"
        safe_exit = decision in {"safe_exit", "abstain", "flag_conflict"}
        if decision == "recommend":
            confidence = 0.86 if chosen and chosen[0].status == TRUE else 0.55
        elif decision == "safe_exit":
            confidence = 0.82 if chosen and chosen[0].status == TRUE else 0.55
        elif decision == "flag_conflict":
            confidence = 0.72
        else:
            confidence = 0.58 if chosen and chosen[0].status == UNKNOWN else 0.42
        confidence = round(max(0.05, min(0.98, confidence)), 3)

        top_judged = judged[: self.top_k]
        candidate_ids = {str(j.edge.id) for j in top_judged}
        evidence_packet: list[dict] = []
        evidence_packet_error = ""
        if self.evidence_packet_k > 0:
            try:
                evidence_packet = self.store.evidence_packet(
                    query_text + "\n" + (question or ""),
                    facts=facts,
                    top_k=self.evidence_packet_k,
                    exclude_ids=candidate_ids,
                )
                for p in evidence_packet:
                    edge = self._edges.get(str(p.get("id") or ""))
                    if edge is None:
                        continue
                    p["guard"] = edge.guard.to_dict() if hasattr(edge.guard, "to_dict") else {}
                    p["head"] = {
                        "var": str(getattr(edge.head, "var", "") or ""),
                        "value": getattr(edge.head, "value", None),
                        "quote": str(getattr(edge.head, "quote", "") or ""),
                    }
                    p["tail"] = [a.text() if hasattr(a, "text") else str(a) for a in edge.tail]
                    if not p.get("section_path"):
                        p["section_path"] = _edge_section_path(edge)
            except Exception as exc:  # noqa: BLE001
                evidence_packet = []
                evidence_packet_error = f"{type(exc).__name__}: {exc}"[:300]

        # 审计轨迹（Tail 输入最多 20 条）：证据规则 + guard + conflict/resolver + Beam 支持/分歧链。
        audit_trail: list[dict] = []
        seen_audit: set[tuple[str, str, str]] = set()

        def _add_audit(item: dict) -> None:
            if len(audit_trail) >= 20:
                return
            key = (
                str(item.get("type") or ""),
                str(item.get("rule_id") or item.get("rule_ids") or ""),
                str(item.get("quote") or "")[:160],
            )
            if key in seen_audit:
                return
            seen_audit.add(key)
            audit_trail.append(item)

        def _judged_audit(j: 规则判断) -> dict:
            ev = j.item.as_evidence()
            ev.update({
                "type": "evidence",
                "quote": str(j.item.quote or j.item.text or "")[:3200],
                "section_path": _edge_section_path(j.edge, j.item),
                "rule_id": j.edge.id,
                "recommendation_id": j.edge.recommendation_id,
                "guideline": j.edge.guideline,
                "section": j.item.section or getattr(j.edge, "section", ""),
                "kind": j.edge.kind,
                "risk_level": j.edge.risk_level,
                "status": j.status,
                "status_reason": j.status_reason(),
                "negative": j.negative,
                "action": j.action,
                "guard": j.edge.guard.to_dict() if hasattr(j.edge.guard, "to_dict") else {},
                "head": {
                    "var": str(getattr(j.edge.head, "var", "") or ""),
                    "value": getattr(j.edge.head, "value", None),
                    "quote": str(getattr(j.edge.head, "quote", "") or ""),
                },
                "tail_details": _enrich_tail_details(j.edge, j.details, j.facts or facts)[:12],
                "details": _enrich_tail_details(j.edge, j.details, j.facts or facts)[:12],
            })
            return ev

        # 先保证已选规则/冲突/出口进入审计，再补 Beam 链，最后补其余 top 候选证据。
        for j in chosen:
            _add_audit(_judged_audit(j))
        if conflict_pair:
            conflict_sections = sorted({
                x for j in conflict_pair for x in _edge_section_path(j.edge, j.item)
            })
            _add_audit({
                "type": "conflict",
                "quote": basis or "候选规则存在冲突/差异，需显式裁决",
                "section_path": conflict_sections,
                "rule_ids": [j.edge.id for j in conflict_pair],
                "statuses": [j.status for j in conflict_pair],
            })
        if decision == "flag_conflict" and resolver:
            _add_audit({
                "type": "resolver",
                "quote": resolver[:800],
                "section_path": [j.edge.guideline for j in chosen if j.edge.guideline],
                "rule_id": chosen[0].edge.id if chosen else "",
                "rule_ids": [j.edge.id for j in chosen],
            })
        for j in chosen:
            g = getattr(j.edge, "guard", None)
            if g is None:
                continue
            if (getattr(g, "priority", 1) != 1 or str(getattr(g, "temporality", "none")) != "none"
                    or str(getattr(g, "exception", ""))):
                _add_audit({
                    "type": "guard",
                    "quote": str(getattr(g, "exception", "") or
                                 f"priority={getattr(g, 'priority', 1)}; temporality={getattr(g, 'temporality', 'none')}")[:400],
                    "section_path": _edge_section_path(j.edge, j.item),
                    "rule_id": j.edge.id,
                    "guard": g.to_dict() if hasattr(g, "to_dict") else {},
                })
        if decision in {"safe_exit", "abstain", "flag_conflict"}:
            _add_audit({
                "type": "exit" if decision == "safe_exit" else "guard",
                "quote": basis,
                "section_path": sorted({x for j in chosen for x in _edge_section_path(j.edge, j.item)}),
                "action": action or ("abstain" if decision == "abstain" else "flag_conflict"),
                "rule_id": chosen[0].edge.id if chosen else "",
                "guard": {"decision": decision, "safe_exit": safe_exit, "executable": executable},
            })
        if beam_trace:
            for label, key in (("supporting", "supporting_chains"), ("divergent", "divergent_chains")):
                for chain in (beam_trace.get(key) or [])[:3]:
                    rid = str(chain.get("rule_id") or "")
                    edge = self._edges.get(rid)
                    quote = str(getattr(edge, "text", "") if edge is not None else
                                f"Beam {label} chain {rid} status={chain.get('status')}")[:1200]
                    _add_audit({
                        "type": "rule",
                        "source": f"beam_{label}_chain",
                        "quote": quote,
                        "section_path": _edge_section_path(edge) if edge is not None else [],
                        "rule_id": rid,
                        "chain": {"rule_id": rid, "rank": chain.get("rank"),
                                  "status": chain.get("status"), "score": chain.get("score"),
                                  "branch": chain.get("branch")},
                    })
        for j in top_judged:
            _add_audit(_judged_audit(j))

        trace = {
            "engine": "VDH-Low deterministic symbolic controller",
            "symbolic_eval": "hgx.推理引擎.eval_tail + safety_exit exit_trigger 派生",
            "query_text_chars": len(query_text),
            "input_facts_head": raw_facts,
            "facts_normalized": {k: v for k, v in facts.items() if k != "__vignette__"},
            "head_missing_fields": head_missing,
            "head_uncertain_fields": head_uncertain,
            "missing_fields": head_missing,
            "uncertain_fields": head_uncertain,
            "top_k": self.top_k,
            "evidence_packet_k": self.evidence_packet_k,
            "candidate_rules": [j.to_dict() for j in top_judged],
            "evidence_packet": evidence_packet,
            "evidence_packet_error": evidence_packet_error,
            "beam": beam_trace,
            "use_beam": self.use_beam,
            "beam_overrides": beam_overrides if self.use_beam else {},
            "local_decision_audit": decision_audit,
            "decision": decision,
            "action": action,
            "basis": basis,
            "resolver": resolver,
            "comparison_intent": comparison_intent,
            "blocked": [j.to_dict() for j in judged if j.status == UNKNOWN][:12],
            "conflicts": [j.to_dict() for j in conflict_pair],
            "audit_trail": audit_trail,
            "audit_trail_count": len(audit_trail),
            "confidence": confidence,
            "executable": executable,
            "safe_exit": safe_exit,
            "rule_ids": [j.edge.id for j in chosen],
            "recommendation_ids": [j.edge.recommendation_id for j in chosen],
        }
        return {
            "decision": decision,
            "executable": executable,
            "safe_exit": safe_exit,
            "confidence": confidence,
            "action": action,
            "resolver": resolver,
            "basis": basis,
            "audit_trail": audit_trail,
            "evidence": [j.item.as_evidence() for j in chosen],
            "rule_ids": trace["rule_ids"],
            "recommendation_ids": trace["recommendation_ids"],
            "beam": beam_trace,
            "evidence_packet": evidence_packet,
            "trace": trace,
            "facts": {k: v for k, v in facts.items() if k != "__vignette__"},
        }
