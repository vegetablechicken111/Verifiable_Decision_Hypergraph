# -*- coding: utf-8 -*-
"""Jev/Decision-guided AND-OR Hypergraph Beam Search（推理期只读）。

设计定位（对齐 Jev 官方层级分类 Beam Search 思想，并适配 VDH 超图与三值逻辑）
============================================================================
1. 超图是 AND-OR 结构：多条候选规则之间是 OR（备选证明路径），一条规则的前件之间是 AND
   （需要逐个核实未知条件）。因此初始播种让每条路径聚焦一条**不同的**候选规则，随后沿
   该规则的前件链逐层向下求证，而不是把预算在多条不同规则之间重复问第一个变量。
2. 分支与路径概率：原子补证用本地 Decision 的 Choice 三态概率分布（supported / contradicted /
   not_documented）。每条路径记录真实边概率 edge_probs，排序主项采用**几何平均分**
   ``exp(mean(log p))``（与官方层级分类 cookbook 一致，深度归一，浅深路径公平比较）。
3. 三值逻辑权威：每条路径的分支只写入**原子级覆盖 overrides**（形如 ``"{edge_id}:{idx}" -> "T"/"F"``），
   只作用于对应规则的那一条前件，绝不伪造化验数值写回全局 facts（避免数值阈值写回重算反变 F，
   以及共享变量污染其它规则）。每次分支变化后重算规则 T/F/U 仍由确定性符号核心完成。
4. 防重复空转：每个原子在当前路径内最多询问一次（``asked`` 集合）。not_documented 分支虽不改
   真值覆盖，但标记该原子已问过，下一轮自动推进到其它未知前件，不再反复重问同一个变量。
5. 预算与深度兼顾：预算 budget 是总 Decision 补证调用次数上限；每轮把下一次预算投给当前
   **分数最高的可扩展路径**（best-first expansion within beam）。高置信主链能一路深入到
   max_depth，遇到低概率歧义时预算自然流向备选路径，从而允许深层证据回头修复浅层歧义。
6. 终态复核（三原语分工）：
   - Choice：补证分支的概率分布来源；
   - Noul（终态真伪回调）：判断补证路径所指向的规则结论是否成立的概率，近 0.5 代表模棱两可；
   - Score（终态评分回调）：按有序证据充分度量表给终态质量打分。
   终态分 = 终态证据复核分与几何平均路径概率加权；不再使用“T 硬加 0.3、F 硬扣 0.1”的偏置打分。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable

EPSILON = 1e-9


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
    # 路径私有原子覆盖与概率轨迹（不污染全局病历事实）
    overrides: dict[str, str] = field(default_factory=dict)
    asked: list[str] = field(default_factory=list)
    edge_probs: list[float] = field(default_factory=list)
    decision_count: int = 0
    p_noul: float | None = None
    score_norm: float | None = None
    path_score: float = 0.0

    def signature(self) -> tuple:
        """路径等价签名：同一规则下真值覆盖完全相同视为同一路径，避免重复状态挤占宽度。"""
        return (self.focus_rule_id, tuple(sorted(self.overrides.items())))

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
            "overrides": dict(self.overrides),
            "edge_probs": [round(float(p), 4) for p in self.edge_probs],
            "decision_count": self.decision_count,
            "p_noul": round(self.p_noul, 4) if self.p_noul is not None else None,
            "score_norm": round(self.score_norm, 4) if self.score_norm is not None else None,
            "path_score": round(self.path_score, 4),
        }


def _status_value(status: Any) -> str:
    s = str(status)
    if s in {"T", "TRUE", "true"}:
        return "T"
    if s in {"F", "FALSE", "false"}:
        return "F"
    return "U"


def _geo_mean(probs: list[float]) -> float:
    """几何平均路径概率（长度归一）；无决策步时返回 1.0。"""
    if not probs:
        return 1.0
    logs = [math.log(max(float(p), EPSILON)) for p in probs]
    return math.exp(sum(logs) / len(logs))


class Jev光束搜索器:
    def __init__(
        self,
        *,
        width: int = 3,
        max_depth: int = 2,
        max_decisions: int = 2,
        confidence_threshold: float = 0.65,
        seed_limit: int | None = None,
        branch_prob_floor: float = 0.15,
        max_verify: int | None = None,
    ) -> None:
        self.width = max(1, int(width))
        self.max_depth = max(0, int(max_depth))
        self.max_decisions = max(0, int(max_decisions))
        self.confidence_threshold = float(confidence_threshold)
        self.seed_limit = max(self.width, int(seed_limit or max(self.width + 2, 4)))
        self.branch_prob_floor = max(0.01, min(0.5, float(branch_prob_floor)))
        self.max_verify = max(1, int(max_verify)) if max_verify is not None else max(1, min(self.width, 4))
        self._serial = itertools.count(1)

    @staticmethod
    def _base_rank_score(rank: int) -> float:
        return 1.0 / (1.0 + max(0, int(rank)))

    def _score_state(self, st: 光束状态) -> float:
        """活动搜索排序分：以几何平均路径概率为主，辅以检索先验、深度进度与终态加成。

        对比旧版修复点：旧版 status T 固定 +0.30、U 仅 +0.05、F -0.10，导致即使 supported
        概率只有 0.08，其变 T 后的分数也恒高于 not_documented=0.92 的分支。这里概率权重占主导，
        低概率猜测的 T 不可能压过高概率的非 T 分支；同时已完成 T 获得小幅加成，鼓励完成证明。
        """
        geo = _geo_mean(st.edge_probs)
        prior = self._base_rank_score(st.focus_rank)
        status = _status_value(st.focus_status)
        state_adj = 0.15 if status == "T" else (-0.05 if status == "F" else 0.0)
        # 深度进度奖励（小幅正权重）抵消初始空路径 geo=1.0 的“未行动优势”，让高置信主链能继续深入；
        # 若补证分支概率低，geo 的大幅下滑会远远超过该进度奖励，低概率猜测仍被压制。
        depth_progress = 0.06 * max(0, st.depth)
        score = 0.65 * geo + 0.15 * prior + depth_progress + state_adj
        st.jev_confidence = geo
        return score

    def _final_score(self, st: 光束状态) -> float:
        geo = _geo_mean(st.edge_probs)
        if st.p_noul is not None:
            if st.score_norm is not None:
                evidence_q = 0.6 * st.p_noul + 0.4 * st.score_norm
            else:
                evidence_q = st.p_noul
            s = 0.65 * evidence_q + 0.35 * geo
        else:
            s = st.score
        if _status_value(st.focus_status) == "F":
            # 已证伪路径不压过可成立的正向证明路径
            s *= 0.3
        return s

    def _forced_ids(self, states: list[光束状态]) -> set[int]:
        """安全护栏：强制保留最高分安全出口负向 T 状态、最高分 U 状态。"""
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

    def _prune_active(
        self, items: list[光束状态]
    ) -> tuple[list[光束状态], list[光束状态]]:
        """活动搜索池去重并按 width 截断；同签名保留 score 较高者。"""
        by_sig: dict[tuple, 光束状态] = {}
        for st in items:
            key = st.signature()
            prev = by_sig.get(key)
            if prev is None or st.score > prev.score:
                by_sig[key] = st
        dedup = sorted(by_sig.values(), key=lambda s: -s.score)
        keep = dedup[: self.width]
        forced = self._forced_ids(dedup)
        have = {s.state_id for s in keep}
        for s in dedup:
            if s.state_id in forced and s.state_id not in have:
                keep.append(s)
                have.add(s.state_id)
        keep_ids = {s.state_id for s in keep}
        pruned = [s for s in dedup if s.state_id not in keep_ids]
        return sorted(keep, key=lambda s: -s.score), pruned

    @staticmethod
    def _branch_probabilities(ans: dict) -> tuple[float, float, float]:
        """从 Choice 三态回答解析 (supported, contradicted, not_documented) 并归一化。"""
        probs = ans.get("probabilities") or {}
        p_sup = float(probs.get("supported") or 0.0)
        p_con = float(probs.get("contradicted") or 0.0)
        p_nd = float(probs.get("not_documented") or 0.0)
        if p_sup + p_con + p_nd <= 1e-6:
            label = str(ans.get("label") or "").strip().lower()
            conf = max(0.0, min(1.0, float(ans.get("confidence") or 0.5)))
            if label in {"supported", "支持", "yes", "true"}:
                p_sup = conf
            elif label in {"contradicted", "否定", "no", "false"}:
                p_con = conf
            else:
                p_nd = conf
        total = p_sup + p_con + p_nd
        if total <= 0:
            return 0.0, 0.0, 1.0
        return p_sup / total, p_con / total, p_nd / total

    @staticmethod
    def _detail_status_for_key(details: list[dict], key: str, var: str) -> str | None:
        for d in details or []:
            if isinstance(d, dict) and str(d.get("atom_key") or "") == key:
                return _status_value(d.get("status"))
        for d in details or []:
            if isinstance(d, dict) and str(d.get("var") or "") == var and not d.get("atom_key"):
                return _status_value(d.get("status"))
        return None

    def _find_next_unknown(
        self, edge: Any, details: list[dict], st: 光束状态
    ) -> tuple[str, Any] | None:
        """找当前路径下第一个状态为 U 且本路径未询问过的原子（跳过 exit_trigger）。"""
        asked = set(st.asked)
        for idx, atom in enumerate(getattr(edge, "tail", []) or []):
            var = str(getattr(atom, "var", "") or "")
            if not var or var == "exit_trigger":
                continue
            key = f"{edge.id}:{idx}"
            if key in asked:
                continue
            d_status = self._detail_status_for_key(details, key, var)
            if d_status == "U":
                return key, atom
        return None

    def _evaluate(
        self, edge: Any, overrides: dict[str, str], facts: dict[str, Any],
        评估: Callable, 重算: Callable | None,
    ) -> tuple[str, list[dict]]:
        if 重算 is not None:
            status, details = 重算(edge, dict(overrides))
        else:
            status, details = 评估(edge, dict(facts))
        return _status_value(status), list(details or [])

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
        重算: Callable[[Any, dict[str, str]], tuple[str, list[dict]]] | None = None,
        终态真伪: Callable[[Any, dict[str, str], list[dict]], float | None] | None = None,
        终态评分: Callable[[Any, dict[str, str], list[dict]], float | None] | None = None,
    ) -> dict:
        """执行超图证明 Beam Search。

        回调约定（向后兼容旧接口，新增回调可选）：
        * ``评估(edge, facts)`` / ``应用(facts, atom, outcome)``：旧兼容路径（用于无 override 的测试）；
        * ``重算(edge, overrides) -> (status, details)``：按路径私有原子覆盖重算三值状态，
          不修改 base_facts；若提供则优先使用；
        * ``终态真伪(edge, overrides, branch) -> float | None``：Noul 原语复核规则结论成立概率；
        * ``终态评分(edge, overrides, branch) -> float | None``：Score 原语给证据充分度打归一化分。
        """
        edge_by_id = {str(j.edge.id): j.edge for j in initial_judged}
        for _, _, e in candidates or []:
            if e is not None:
                edge_by_id[str(getattr(e, "id", ""))] = e

        state_list: list[光束状态] = []
        judged_sorted = sorted(initial_judged, key=lambda j: int(getattr(j, "rank", 999)))
        seeded = [j for j in judged_sorted if _status_value(getattr(j, "status", "U")) != "F"]
        for j in seeded[: self.seed_limit]:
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
            st.path_score = st.score
            if status == "T":
                st.supported_rules = [st.focus_rule_id]
            else:
                st.divergent_rules = [st.focus_rule_id]
            state_list.append(st)

        budget_total = self.max_decisions if max_decisions is None else max(0, int(max_decisions))
        budget = budget_total

        if not state_list:
            return {
                "best": None, "best_facts": dict(base_facts), "best_overrides": {},
                "states": [], "pruned_states": [], "supporting_chains": [], "divergent_chains": [],
                "audit": [], "budget_used": 0, "budget_total": budget_total, "verify_calls": 0,
                "width": self.width, "depth": self.max_depth,
                "symbolic_validity_authority": "VDH 三值 eval_tail（Beam 提供原子级补证假设，符号核心裁决 T/F/U）",
            }

        # active_beam 只放仍可扩展的 U 路径（按 width 截断）；已完成的终态放进 terminals 继续竞争 best
        active_beam, pruned = self._prune_active(state_list)
        terminals: list[光束状态] = []
        audit: list[dict] = []

        def _is_expandable(st: 光束状态) -> bool:
            if st.focus_status != "U" or st.depth >= self.max_depth:
                return False
            edge = edge_by_id.get(st.focus_rule_id)
            if edge is None:
                return False
            _, details = self._evaluate(edge, st.overrides, st.facts, 评估, 重算)
            return self._find_next_unknown(edge, details, st) is not None

        while budget > 0 and active_beam:
            still_active: list[光束状态] = []
            for st in active_beam:
                if _is_expandable(st):
                    still_active.append(st)
                else:
                    terminals.append(st)
            active_beam = still_active
            if not active_beam:
                break

            # 把本次预算投给当前分数最高的可扩展路径，让高置信链连续深入而非每层被平摊
            target = max(active_beam, key=lambda s: s.score)
            active_beam = [s for s in active_beam if s.state_id != target.state_id]
            edge = edge_by_id.get(target.focus_rule_id)
            if edge is None:
                continue
            _, details = self._evaluate(edge, target.overrides, target.facts, 评估, 重算)
            nxt = self._find_next_unknown(edge, details, target)
            if nxt is None:
                terminals.append(target)
                continue
            key, atom = nxt
            try:
                ans = 判断(atom, edge)
            except Exception as exc:  # noqa: BLE001
                audit.append({
                    "stage": "beam_decision_error", "state": target.state_id,
                    "rule_id": target.focus_rule_id, "var": str(atom.var),
                    "error": str(exc)[:240],
                })
                # 调用失败也标记已问，防止死循环重试同一失败原子
                target.asked = list(target.asked) + [key]
                active_beam.append(target)
                continue

            budget -= 1
            p_sup, p_con, p_nd = self._branch_probabilities(ans)
            conf = float(ans.get("confidence") or 0.0)
            branches = [("supported", p_sup), ("contradicted", p_con), ("not_documented", p_nd)]
            kept_branches = [b for b in branches if b[1] >= self.branch_prob_floor]
            if not kept_branches:
                kept_branches = [max(branches, key=lambda x: x[1])]
            kept_branches.sort(key=lambda x: -x[1])

            audit.append({
                "stage": "beam_decision", "state": target.state_id, "rule_id": target.focus_rule_id,
                "var": str(atom.var), "atom_key": key,
                "op": str(getattr(atom, "op", "")), "value": getattr(atom, "value", None),
                "label": ans.get("label") or "", "confidence": round(conf, 4),
                "branch_probs": {k: round(v, 4) for k, v in kept_branches},
                "model": ans.get("model") or "",
            })

            for branch_label, branch_prob in kept_branches:
                child_overrides = dict(target.overrides)
                if branch_label == "supported":
                    child_overrides[key] = "T"
                elif branch_label == "contradicted":
                    child_overrides[key] = "F"
                # not_documented：不加真值覆盖，但计入 asked，确保下一轮推进到其它未知前件
                child_asked = list(target.asked) + [key]
                child_facts = 应用(dict(target.facts), atom, branch_label)
                child = 光束状态(
                    state_id=next(self._serial),
                    focus_rule_id=target.focus_rule_id,
                    focus_rank=target.focus_rank,
                    focus_status="U",
                    focus_negative=target.focus_negative,
                    focus_action=target.focus_action,
                    facts=child_facts,
                    score=0.0,
                    depth=target.depth + 1,
                    branch=target.branch + [{
                        "rule_id": target.focus_rule_id, "var": str(atom.var),
                        "atom_key": key,
                        "outcome": branch_label, "prob": round(branch_prob, 4),
                        "confidence": round(conf, 4),
                        "primitive": "choice",
                    }],
                    overrides=child_overrides,
                    asked=child_asked,
                    edge_probs=list(target.edge_probs) + [max(branch_prob, EPSILON)],
                    decision_count=target.decision_count + 1,
                    detail=f"Choice {atom.var}->{branch_label}",
                )
                child_status, _ = self._evaluate(edge, child.overrides, child.facts, 评估, 重算)
                child.focus_status = child_status
                child.supported_rules = list(dict.fromkeys(
                    target.supported_rules + ([child.focus_rule_id] if child_status == "T" else [])
                ))
                child.divergent_rules = list(dict.fromkeys(
                    target.divergent_rules + ([child.focus_rule_id] if child_status != "T" else [])
                ))
                child.score = self._score_state(child)

                if child.focus_status == "U" and child.depth < self.max_depth:
                    active_beam.append(child)
                else:
                    terminals.append(child)

            active_beam, new_pruned = self._prune_active(active_beam)
            pruned.extend(new_pruned)

        # 剩余未扩展的活动路径也并入候选（代表当前最优的不完整假设）
        candidates_final: list[光束状态] = []
        seen_sig: set[tuple] = set()
        for st in active_beam + terminals:
            sig = st.signature()
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            candidates_final.append(st)

        # 终态复核：对得分靠前的非 F 路径用 Noul（结论成立概率）与 Score（证据充分度）复核
        prelim = sorted(candidates_final, key=lambda s: -s.score)
        verify_targets = [s for s in prelim if s.focus_status != "F"][: self.max_verify]
        verify_calls = 0
        if verify_targets and (终态真伪 is not None or 终态评分 is not None):
            for st in verify_targets:
                edge = edge_by_id.get(st.focus_rule_id)
                if edge is None:
                    continue
                if 终态真伪 is not None:
                    try:
                        p_noul = 终态真伪(edge, st.overrides, st.branch)
                        if p_noul is not None:
                            st.p_noul = max(0.0, min(1.0, float(p_noul)))
                    except Exception as exc:  # noqa: BLE001
                        audit.append({"stage": "beam_noul_error", "rule_id": st.focus_rule_id,
                                      "error": str(exc)[:200]})
                if st.focus_status == "T" and 终态评分 is not None:
                    try:
                        sc = 终态评分(edge, st.overrides, st.branch)
                        if sc is not None:
                            st.score_norm = max(0.0, min(1.0, float(sc)))
                    except Exception as exc:  # noqa: BLE001
                        audit.append({"stage": "beam_score_error", "rule_id": st.focus_rule_id,
                                      "error": str(exc)[:200]})
                verify_calls += 1

        for st in candidates_final:
            st.path_score = round(self._final_score(st), 4)
        final_ordered = sorted(
            candidates_final,
            key=lambda s: (-s.path_score, -s.score, s.depth),
        )
        best = final_ordered[0] if final_ordered else None
        supporting_chains = [
            {"rule_id": s.focus_rule_id, "rank": s.focus_rank, "status": s.focus_status,
             "score": round(s.path_score, 4), "p_noul": round(s.p_noul, 4) if s.p_noul is not None else None,
             "branch": s.branch}
            for s in final_ordered if s.focus_status == "T"
        ]
        divergent_chains = [
            {"rule_id": s.focus_rule_id, "rank": s.focus_rank, "status": s.focus_status,
             "score": round(s.path_score, 4), "branch": s.branch}
            for s in final_ordered if s.focus_status != "T"
        ]
        pruned_sorted = sorted(pruned, key=lambda s: -s.score)
        return {
            "best": best.to_dict() if best else None,
            "best_facts": dict(best.facts) if best else dict(base_facts),
            "best_overrides": dict(best.overrides) if best else {},
            "states": [s.to_dict() for s in final_ordered],
            "pruned_states": [s.to_dict() for s in pruned_sorted[:12]],
            "supporting_chains": supporting_chains,
            "divergent_chains": divergent_chains,
            "audit": audit,
            "budget_used": budget_total - budget,
            "budget_total": budget_total,
            "verify_calls": verify_calls,
            "width": self.width,
            "depth": self.max_depth,
            "symbolic_validity_authority": "VDH 三值 eval_tail（Beam 提供原子级补证假设，符号核心裁决 T/F/U）",
        }


def 汇总光束轨迹(result: dict) -> dict:
    """给 DecisionTrace 用的精简 Beam 摘要。"""
    return {
        "engine": "Jev/Decision-guided AND-OR Hypergraph Beam Search (Noul/Score terminal check)",
        "width": result.get("width"),
        "depth": result.get("depth"),
        "budget_used": result.get("budget_used"),
        "budget_total": result.get("budget_total"),
        "verify_calls": result.get("verify_calls"),
        "best": result.get("best"),
        "states": result.get("states", [])[:8],
        "pruned_states": result.get("pruned_states", [])[:5],
        "supporting_chains": result.get("supporting_chains", [])[:8],
        "divergent_chains": result.get("divergent_chains", [])[:8],
        "audit": result.get("audit", [])[:8],
        "symbolic_validity_authority": result.get("symbolic_validity_authority"),
    }
