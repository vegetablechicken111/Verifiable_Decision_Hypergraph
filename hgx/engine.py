# -*- coding: utf-8 -*-
"""三值逻辑正向链推理引擎，带证据来源和撤回分析。

为什么用三个值（T/F/U）而不是布尔值：化验值缺失和化验值正常不是一回事。
如果把 ``unknown`` 当作 ``false``，所有依赖该变量的规则都会被静默关掉，
系统看起来很自信，其实错得离谱。

本引擎的做法是：

* ``unknown`` 会沿着前件传播；
* 只要有一个前件是 unknown，规则就不触发，而不是当成 false；
* 被阻塞的规则会记入 ``blocked``，用于回答“为什么没有推出这个结论”。

命令行用法（间接调用）：

    python main.py run                              # 使用内置示例患者
    python main.py run --patient data/patient.json  # 使用自己的患者事实 JSON
    python main.py run --explain oac_recommended    # 解释某个结论

撤回实验 ``retract()`` 会先完整求解一次，再删掉一个输入事实完整求解一次，
比较两次结果。它是“局部性分析”，不是增量求解器，也不是数据导入增量。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

TRUE = "T"
FALSE = "F"
UNKNOWN = "U"

CONFLICT = "__conflict__"


def _num(x: Any) -> float | None:
    try:
        if isinstance(x, bool):
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return abs(na - nb) < 1e-9
    return str(a).strip().lower() == str(b).strip().lower()


def _is_missing(v: Any) -> bool:
    # "uncertain" 是抽取阶段常见的模糊取值，必须按未知处理，不能当作 False 或正常值。
    return v is None or (
        isinstance(v, str)
        and v.strip().lower() in {
            "", "unknown", "uncertain", "indeterminate", "none", "null", "nan", "n/a", "na",
        }
    )


def eval_atom(atom, state: dict[str, Any]) -> str:
    var = atom.var
    if var not in state or _is_missing(state.get(var)):
        return UNKNOWN
    val = state[var]
    op = atom.op
    if op == "exists":
        res = TRUE if not _is_missing(val) else FALSE
    elif op == "not_exists":
        res = FALSE if not _is_missing(val) else TRUE
    elif op == "eq":
        res = TRUE if _eq(val, atom.value) else FALSE
    elif op == "neq":
        res = FALSE if _eq(val, atom.value) else TRUE
    elif op in {"gt", "gte", "lt", "lte"}:
        nv, nt = _num(val), _num(atom.value)
        if nv is None or nt is None:
            res = UNKNOWN
        else:
            res = TRUE if {
                "gt": nv > nt, "gte": nv >= nt, "lt": nv < nt, "lte": nv <= nt
            }[op] else FALSE
    elif op == "in":
        options = atom.value if isinstance(atom.value, (list, tuple, set)) else [atom.value]
        res = TRUE if any(_eq(val, o) for o in options) else FALSE
    else:
        res = UNKNOWN

    if atom.negated:
        if res == TRUE:
            return FALSE
        if res == FALSE:
            return TRUE
    return res


def eval_tail(tail, state: dict[str, Any]) -> tuple[str, list[dict]]:
    """Kleene conjunction, returning the status of every atom for explanations."""
    details = []
    statuses = []
    for atom in tail:
        s = eval_atom(atom, state)
        statuses.append(s)
        details.append({"atom": atom.text(), "var": atom.var, "status": s})
    if all(s == TRUE for s in statuses):
        return TRUE, details
    if any(s == FALSE for s in statuses):
        return FALSE, details
    return UNKNOWN, details


@dataclass
class Derivation:
    var: str
    value: Any
    rule: str
    guideline: str
    depth: int
    support: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)


@dataclass
class RunResult:
    state: dict[str, Any]
    derivations: dict[str, Derivation]
    conflicts: list[dict]
    blocked: list[dict]
    iterations: int
    fired: list[str]

    def explain(self, var: str) -> dict:
        d = self.derivations.get(var)
        if not d:
            return {"var": var, "derived": False, "why_not": self.why_not(var)}
        return {
            "var": var,
            "derived": True,
            "value": d.value,
            "rule": d.rule,
            "guideline": d.guideline,
            "support": d.support,
            "facts": d.facts,
        }

    def why_not(self, var: str) -> list[dict]:
        out = []
        for b in self.blocked:
            if b["head_var"] == var:
                out.append(b)
        return out


def solve(
    edges,
    facts: dict[str, Any],
    *,
    max_iter: int = 200,
    allow_override: bool = True,
) -> RunResult:
    by_id = {e.id: e for e in edges}
    state: dict[str, Any] = {k: v for k, v in facts.items()}
    derivations: dict[str, Derivation] = {}
    priorities: dict[str, int] = {}
    conflicts: list[dict] = []
    blocked: list[dict] = []
    blocked_seen: set[str] = set()
    fired: list[str] = []
    fired_set: set[str] = set()

    for _ in range(max_iter):
        changed = False
        for e in edges:
            # fallback 是“待人工复核”的审计占位，不是可执行临床规则。
            # 如果把它送进推理，会把 34 个患者的未知状态误记成阻塞原因。
            if getattr(e, "origin", "") == "fallback":
                continue
            if e.id in fired_set:
                continue
            status, details = eval_tail(e.tail, state)
            if status == FALSE:
                continue
            if status == UNKNOWN:
                if e.id not in blocked_seen:
                    blocked_seen.add(e.id)
                    blocked.append(
                        {
                            "rule": e.id,
                            "head_var": e.head.var,
                            "reason": "unknown_condition",
                            "detail": [d for d in details if d["status"] == UNKNOWN],
                            "guideline": e.guideline,
                        }
                    )
                continue

            head_var = e.head.var
            new_val = e.head.value
            if _is_missing(new_val):
                # 结论值本身是 uncertain/unknown 时，不要把它写成结论；
                # 记录成阻塞原因，交给 why-not 解释和人工复核。
                if e.id not in blocked_seen:
                    blocked_seen.add(e.id)
                    blocked.append(
                        {
                            "rule": e.id,
                            "head_var": head_var,
                            "reason": "uncertain_head_value",
                            "detail": [{"var": head_var, "status": UNKNOWN}],
                            "guideline": e.guideline,
                        }
                    )
                continue

            if head_var in state and not _is_missing(state.get(head_var)) and not _eq(state[head_var], new_val):
                current_pri = priorities.get(head_var, 0)
                if allow_override and e.guard.priority > current_pri:
                    conflicts.append(
                        {
                            "var": head_var,
                            "winner": e.id,
                            "loser": derivations[head_var].rule if head_var in derivations else None,
                            "old": state[head_var],
                            "new": new_val,
                            "resolved_by": f"priority {e.guard.priority}>{current_pri}",
                        }
                    )
                    state[head_var] = new_val
                    priorities[head_var] = e.guard.priority
                    derivations[head_var] = _derive(e, derivations, state, facts)
                    fired.append(e.id)
                    fired_set.add(e.id)
                    changed = True
                    continue
                if allow_override and e.guard.priority == current_pri:
                    conflicts.append(
                        {
                            "var": head_var,
                            "winner": derivations[head_var].rule if head_var in derivations else None,
                            "loser": e.id,
                            "old": state[head_var],
                            "new": new_val,
                            "resolved_by": "unresolved_equal_priority",
                        }
                    )
                    state[head_var] = CONFLICT
                    fired_set.add(e.id)
                    changed = True
                continue

            if head_var in state and _eq(state[head_var], new_val):
                fired_set.add(e.id)
                continue

            state[head_var] = new_val
            priorities[head_var] = e.guard.priority
            derivations[head_var] = _derive(e, derivations, state, facts)
            fired.append(e.id)
            fired_set.add(e.id)
            changed = True
        if not changed:
            break

    return RunResult(
        state=state,
        derivations=derivations,
        conflicts=conflicts,
        blocked=blocked,
        iterations=len(fired),
        fired=fired,
    )


def _derive(e, derivations, state, facts) -> Derivation:
    support: set[str] = set()
    fact_set: set[str] = set()
    depth = 0
    for atom in e.tail:
        if atom.var in derivations:
            d = derivations[atom.var]
            support.add(d.rule)
            support.update(d.support)
            fact_set.update(d.facts)
            depth = max(depth, d.depth + 1)
        else:
            fact_set.add(atom.var)
    support.add(e.id)
    return Derivation(
        var=e.head.var,
        value=e.head.value,
        rule=e.id,
        guideline=e.guideline,
        depth=depth,
        support=sorted(support),
        facts=sorted(fact_set),
    )


def retract(edges, facts: dict[str, Any], removed: str, **kwargs) -> dict:
    """Recompute after removing one input and report what changed.

    This is the incremental consistency check: a retraction is *local* when the
    changed set is small, and the minimal retraction set is the set of rules
    that actually used the removed fact.
    """
    before = solve(edges, facts, **kwargs)
    after_facts = {k: v for k, v in facts.items() if k != removed}
    after = solve(edges, after_facts, **kwargs)

    changed = []
    for var, d in before.derivations.items():
        nd = after.derivations.get(var)
        if nd is None:
            changed.append({"var": var, "change": "withdrawn", "was": d.value, "rule": d.rule})
        elif not _eq(d.value, nd.value):
            changed.append(
                {"var": var, "change": "value_changed", "was": d.value, "now": nd.value, "rule": nd.rule}
            )
    affected_rules = sorted(
        {c["rule"] for c in changed if c.get("rule")}
        | {d.rule for d in after.derivations.values() if removed in d.facts}
    )
    used = sorted({d.rule for d in before.derivations.values() if removed in d.facts})
    return {
        "removed": removed,
        "before": len(before.derivations),
        "after": len(after.derivations),
        "changed": changed,
        "affected_rules": affected_rules,
        "rules_using_fact": used,
        "local": len(affected_rules) <= max(1, int(0.1 * len(edges))),
    }


def witness(edge) -> dict[str, Any]:
    """A minimal patient state that satisfies a rule's tail.

    Negated atoms need the opposite assignment from their positive form, so we
    build the positive value first and then flip it when `negated` is set.
    """
    state: dict[str, Any] = {}
    for atom in edge.tail:
        v = atom.value
        if atom.op in {"gte", "gt"}:
            n = _num(v)
            val = (n if n is not None else 0) + 1
        elif atom.op in {"lte", "lt"}:
            n = _num(v)
            val = (n if n is not None else 0) - 1
        elif atom.op == "in":
            opts = v if isinstance(v, (list, tuple)) else [v]
            val = opts[0] if opts else True
        elif atom.op == "exists":
            val = True
        elif atom.op == "not_exists":
            val = None
        else:
            val = v

        if atom.negated:
            if atom.op in {"gte", "gt"}:
                n = _num(v)
                val = (n if n is not None else 0) - 1
            elif atom.op in {"lte", "lt"}:
                n = _num(v)
                val = (n if n is not None else 0) + 1
            elif atom.op == "exists":
                val = None
            elif atom.op == "not_exists":
                val = True
            elif atom.op == "in":
                opts = v if isinstance(v, (list, tuple)) else [v]
                val = "__other__" if "__other__" not in opts else "__other2__"
            elif isinstance(v, bool):
                val = not v
            elif isinstance(v, (int, float)):
                val = v + 1
            else:
                val = "__other__"
        state[atom.var] = val
    return state
