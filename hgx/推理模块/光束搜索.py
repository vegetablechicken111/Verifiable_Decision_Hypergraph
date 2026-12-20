# -*- coding: utf-8 -*-
"""Jev/Decision-guided AND-OR Hypergraph Beam Search（推理期只读）。

定位
====
* 本模块不调用生成式 LLM；分支判断来自本地 Decision/Jev 模型（可选）。
* 光束搜索只决定「保留哪些证明/补证分支、按什么顺序继续探索」；
  ``状态 T/F/U`` 始终由 VDH 确定性符号求值回调给出。
* 与 TypeSafe 层级分类 cookbook 的差异：
  - 不是互斥分类树，不能用 ``prod(p_i)`` 当作临床概率；
  - VDH 允许规则同时成立、共享 Atom、未知 U 分支、冲突/禁忌/Safe-Exit；
  - 因此这里使用可解释的线性排序分 + 强制保留安全分支，并保留被剪枝记录。

流程图（对应设计文档 §3.6 / §13）：
    seed: top candidate rules (rerank rank + symbolic status)
      → expand: 对 U 状态用本地 Decision 取局部语义支持/否定/未记录概率
      → branch: 更新查询期事实快照 → 确定性重算前件 T/F/U
      → score: 检索分 + 符号状态 + Jev 分支概率 + 安全/风险先验 - 深度成本
      → prune: Top-K；但强制保留至少一个禁忌/安全出口状态与最高 U 状态
      → return best state + P+ / P- + pruned audit
      → controller 再在 best facts 上用现有 VDH 三值引擎与决策策略输出冻结结论
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class 光束状态:
    state_id: int
    focus_rule_id: str
    focus_rank: int
    focus_status: str
    focus_negative: bool
    focus_action: str
    facts: dict[str, Any]
    score: float
    depth: int = 0
    branch: list[dict] = field(default_factory=list)
    jev_confidence: float = 0.0
    supported_rules: list[str] = field(default_factory=list)
    divergent_rules: list[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "state_id": self.state_id,
            "focus_rule_id": self.focus_rule_id,
            "focus_rank": self.focus_rank,
            "focus_status": self.focus_status,
            "focus_negative": self.focus_negative,
            "focus_action": self.focus_action,
            "score": round(self.score, 4),
            "depth": self.depth,
            "branch": self.branch,
            "jev_confidence": round(self.jev_confidence, 4),
            "supported_rules": self.supported_rules,
            "divergent_rules": self.divergent_rules,
            "detail": self.detail,
        }


def _status_value(status: Any) -> str:
    s = str(status)
    if s in {"T", "TRUE", "true"}:
        return "T"
    if s in {"F", "FALSE", "false"}:
        return "F"
    return "U"


class Jev光束搜索器:
    def __init__(
        self,
        *,
        width: int = 3,
        max_depth: int = 2,
        max_decisions: int = 2,
        confidence_threshold: float = 0.65,
        seed_limit: int | None = None,
    ) -> None:
        self.width = max(1, int(width))
        self.max_depth = max(0, int(max_depth))
        self.max_decisions = max(0, int(max_decisions))
        self.confidence_threshold = float(confidence_threshold)
        self.seed_limit = max(self.width, int(seed_limit or max(self.width + 2, 4)))
        self._serial = itertools.count(1)

    @staticmethod
    def _base_rank_score(rank: int) -> float:
        return 1.0 / (1.0 + max(0, int(rank)))

    def _score_state(self, st: 光束状态) -> float:
        base = self._base_rank_score(st.focus_rank)
        status = _status_value(st.focus_status)
        status_part = 0.30 if status == "T" else (0.05 if status == "U" else -0.10)
        safety_part = 0.18 if (status == "T" and st.focus_negative) else 0.0
        jev_part = 0.15 * max(0.0, min(1.0, float(st.jev_confidence)))
        cost = 0.02 * max(0, st.depth)
        return base + status_part + safety_part + jev_part - cost

    def _forced_ids(self, states: list[光束状态]) -> set[int]:
        """强制保留：最高分安全出口负向 T 状态、最高分 U 状态。"""
        keep: set[int] = set()
        neg = sorted(
            [s for s in states if _status_value(s.focus_status) == "T" and s.focus_negative],
            key=lambda s: -s.score,
        )
        if neg:
            keep.add(neg[0].state_id)
        unk = sorted([s for s in states if _status_value(s.focus_status) == "U"], key=lambda s: -s.score)
        if unk:
            keep.add(unk[0].state_id)
        return keep

    def 搜索(
        self,
        *,
        candidates: list[tuple[int, Any, Any]],
        initial_judged: list[Any],
        base_facts: dict[str, Any],
        评估: Callable[[Any, dict[str, Any]], tuple[str, list[dict]]],
        判断: Callable[[Any, Any], dict],
        应用: Callable[[dict[str, Any], Any, str], dict[str, Any]],
        max_decisions: int | None = None,
    ) -> dict:
        """执行光束搜索；candidates=(rank,item,edge)，initial_judged 是规则判断对象列表。"""
        edge_by_id = {str(getattr(j.edge, "id", "")): j.edge for j in initial_judged}
        state_list: list[光束状态] = []
        # 只从排序靠前的候选播种；其余仍保留在控制器候选与审计里
        judged_sorted = sorted(initial_judged, key=lambda j: int(getattr(j, "rank", 999)))
        for j in judged_sorted[: self.seed_limit]:
            status = _status_value(getattr(j, "status", "U"))
            st = 光束状态(
                state_id=next(self._serial),
                focus_rule_id=str(j.edge.id),
                focus_rank=int(getattr(j, "rank", 999)),
                focus_status=status,
                focus_negative=bool(getattr(j, "negative", False)),
                focus_action=str(getattr(j, "action", "") or ""),
                facts=dict(base_facts),
                score=0.0,
                detail="seed",
            )
            st.score = self._score_state(st)
            if status == "T":
                st.supported_rules = [st.focus_rule_id]
            else:
                st.divergent_rules = [st.focus_rule_id]
            state_list.append(st)
        if not state_list:
            return {
                "best": None, "best_facts": dict(base_facts), "states": [], "pruned_states": [],
                "supporting_chains": [], "divergent_chains": [], "audit": [],
                "budget_used": 0, "width": self.width, "depth": self.max_depth,
                "symbolic_validity_authority": "VDH 三值 eval_tail（Beam 只排序探索，不改结论）",
            }

        budget = self.max_decisions if max_decisions is None else max(0, int(max_decisions))
        # 先做一次 prune，保留最高分 + 强制安全/U
        def _prune(items: list[光束状态]) -> tuple[list[光束状态], list[光束状态]]:
            items = sorted(items, key=lambda s: -s.score)
            keep = items[: self.width]
            forced = self._forced_ids(items)
            have = {s.state_id for s in keep}
            for s in items:
                if s.state_id in forced and s.state_id not in have:
                    keep.append(s)
                    have.add(s.state_id)
            keep_ids = {s.state_id for s in keep}
            pruned = [s for s in items if s.state_id not in keep_ids]
            return sorted(keep, key=lambda s: -s.score), pruned

        beam, pruned = _prune(state_list)
        audit: list[dict] = []
        step = 0
        while step < self.max_depth and budget > 0:
            step += 1
            changed = False
            next_states: list[光束状态] = []
            # 按分数遍历当前 beam；非 U/已达深度的状态原样保留，参与下一轮竞争
            for st in sorted(beam, key=lambda x: -x.score):
                if _status_value(st.focus_status) != "U" or st.depth >= self.max_depth or budget <= 0:
                    next_states.append(st)
                    continue
                edge = edge_by_id.get(st.focus_rule_id)
                if edge is None:
                    next_states.append(st)
                    continue
                try:
                    _, details = 评估(edge, st.facts)
                except Exception:  # noqa: BLE001
                    next_states.append(st)
                    continue
                unknown_atoms = [
                    d for d in details
                    if str(d.get("status")) == "U" and str(d.get("var") or "") != "exit_trigger"
                ]
                if not unknown_atoms:
                    next_states.append(st)
                    continue
                detail = unknown_atoms[0]
                atom = None
                for a in getattr(edge, "tail", []) or []:
                    if str(a.var) == str(detail.get("var")):
                        atom = a
                        break
                if atom is None:
                    next_states.append(st)
                    continue
                try:
                    ans = 判断(atom, edge)
                except Exception as exc:  # noqa: BLE001
                    audit.append({"stage": "beam_decision_error", "state": st.state_id,
                                  "rule_id": st.focus_rule_id, "var": str(atom.var),
                                  "error": str(exc)[:240]})
                    next_states.append(st)
                    continue
                budget -= 1
                changed = True
                probs = ans.get("probabilities") or {}
                label = str(ans.get("label") or "").strip().lower()
                conf = float(ans.get("confidence") or 0.0)
                # 将模型标签映射为 3 个分支概率；模型没给完整分布时用 confidence 构造
                p_sup = float(probs.get("supported") or 0.0)
                p_con = float(probs.get("contradicted") or 0.0)
                p_nd = float(probs.get("not_documented") or 0.0)
                if p_sup + p_con + p_nd <= 1e-6:
                    if label in {"supported", "支持", "yes", "true"}:
                        p_sup = conf
                    elif label in {"contradicted", "否定", "no", "false"}:
                        p_con = conf
                    else:
                        p_nd = conf
                total = p_sup + p_con + p_nd
                if total > 0:
                    p_sup, p_con, p_nd = p_sup / total, p_con / total, p_nd / total
                branches = [("supported", p_sup), ("contradicted", p_con), ("not_documented", p_nd)]
                # 保留概率分支：主分支 + 任何 >= 0.15 的分支；最多 3 个，防止组合爆炸
                branches = [b for b in branches if b[1] >= 0.08]
                if not branches:
                    branches = [("not_documented", 1.0)]
                branches.sort(key=lambda x: -x[1])
                audit.append({
                    "stage": "beam_decision", "state": st.state_id, "rule_id": st.focus_rule_id,
                    "var": str(atom.var), "op": str(getattr(atom, "op", "")),
                    "value": getattr(atom, "value", None),
                    "label": label, "confidence": round(conf, 4),
                    "branch_probs": {k: round(v, 4) for k, v in branches},
                    "model": ans.get("model") or "",
                })
                for branch_label, branch_prob in branches:
                    child_facts = 应用(dict(st.facts), atom, branch_label)
                    # 用确定性回调重算焦点规则状态
                    status2, _ = 评估(edge, child_facts)
                    status2 = _status_value(status2)
                    child = 光束状态(
                        state_id=next(self._serial),
                        focus_rule_id=st.focus_rule_id,
                        focus_rank=st.focus_rank,
                        focus_status=status2,
                        focus_negative=st.focus_negative,
                        focus_action=st.focus_action,
                        facts=child_facts,
                        score=0.0,
                        depth=st.depth + 1,
                        branch=st.branch + [{
                            "rule_id": st.focus_rule_id, "var": str(atom.var),
                            "outcome": branch_label, "prob": round(branch_prob, 4),
                            "confidence": round(conf, 4),
                        }],
                        jev_confidence=branch_prob,
                        supported_rules=list(dict.fromkeys(
                            st.supported_rules + ([st.focus_rule_id] if status2 == "T" else [])
                        )),
                        divergent_rules=list(dict.fromkeys(
                            st.divergent_rules + ([st.focus_rule_id] if status2 != "T" else [])
                        )),
                        detail=f"Jev {atom.var}->{branch_label}",
                    )
                    child.score = self._score_state(child)
                    next_states.append(child)
                # 一个 U 状态完成补证分支后不再把原 U 状态重复发送
            if not changed:
                break
            all_states = next_states + pruned  # 被剪枝的历史状态保留在审计，不重新进 beam
            beam, new_pruned = _prune(next_states)
            pruned.extend(new_pruned)
            if not beam:
                break
        beam.sort(key=lambda s: -s.score)
        best = beam[0] if beam else None
        pruned.sort(key=lambda s: -s.score)
        # 汇总 P+ / P-：状态层给出支持/分歧证据链，方便上层审计；不替代符号验证
        supporting_chains = [
            {"rule_id": s.focus_rule_id, "rank": s.focus_rank, "status": s.focus_status,
             "score": round(s.score, 4), "branch": s.branch}
            for s in beam if _status_value(s.focus_status) == "T"
        ]
        divergent_chains = [
            {"rule_id": s.focus_rule_id, "rank": s.focus_rank, "status": s.focus_status,
             "score": round(s.score, 4), "branch": s.branch}
            for s in beam if _status_value(s.focus_status) != "T"
        ]
        return {
            "best": best.to_dict() if best else None,
            "best_facts": dict(best.facts) if best else dict(base_facts),
            "states": [s.to_dict() for s in sorted(beam, key=lambda x: -x.score)],
            "pruned_states": [s.to_dict() for s in pruned[:12]],
            "supporting_chains": supporting_chains,
            "divergent_chains": divergent_chains,
            "audit": audit,
            "budget_used": (self.max_decisions if max_decisions is None else max(0, int(max_decisions))) - budget,
            "budget_total": self.max_decisions if max_decisions is None else max(0, int(max_decisions)),
            "width": self.width,
            "depth": self.max_depth,
            "symbolic_validity_authority": "VDH 三值 eval_tail（Beam 只排序探索，不改结论）",
        }


def 汇总光束轨迹(result: dict) -> dict:
    """给 DecisionTrace 用的精简 Beam 摘要。"""
    return {
        "engine": "Jev/Decision-guided AND-OR Hypergraph Beam Search",
        "width": result.get("width"),
        "depth": result.get("depth"),
        "budget_used": result.get("budget_used"),
        "budget_total": result.get("budget_total"),
        "best": result.get("best"),
        "states": result.get("states", [])[:8],
        "pruned_states": result.get("pruned_states", [])[:5],
        "supporting_chains": result.get("supporting_chains", [])[:8],
        "divergent_chains": result.get("divergent_chains", [])[:8],
        "audit": result.get("audit", [])[:8],
        "symbolic_validity_authority": result.get("symbolic_validity_authority"),
    }
