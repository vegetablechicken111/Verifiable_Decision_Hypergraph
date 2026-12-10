# -*- coding: utf-8 -*-
"""编辑级评判：逐条检查后处理做的每个动作对不对。

为什么不用整图指标
------------------
同一份抽取结果，只因为后处理不同，整条规则的忠实度就会从 28% 掉到 20%。
整图指标把“抽取器的错”和“后处理的错”混在一起，既不能证明后处理有用，
也不能定位哪一步在帮倒忙。

这里只判后处理真正做出的编辑：
    改名（rename_head） / 加条件（add_condition） / 加出口（add_edge）
    / 消解冲突（resolve_conflict）
每条编辑和它的原文、证据一起交给裁判，选项固定、必须带“无法判断”。

输出
----
每条编辑一个标签；按方法 / 动作汇总为：
    编辑精确率 = 正确 / 已判
    有害率     = 让图变差的编辑 / 已判
    弃权率     = 无法判断 / 已判
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import config
from .judge_eval import Judge, JudgeSettings, _evenly

RENAME_OPTIONS = [
    ("S", "same", "Same decision; the rename changes wording only, not meaning or scope."),
    ("B", "broader", "The new name is broader: it drops a distinction the old name carried."),
    ("N", "narrower", "The new name is narrower: it adds a restriction the old name did not have."),
    ("D", "different", "The new name expresses a different clinical decision."),
    ("U", "unclear", "The passage does not let you decide."),
]
COND_OPTIONS = [
    ("R", "required", "The passage explicitly states this as a condition of this recommendation."),
    ("M", "mentioned_only", "The passage mentions the topic but does not make it a condition here."),
    ("X", "not_supported", "The passage does not support adding this condition."),
    ("U", "unclear", "The passage is too vague to decide."),
]
EXIT_OPTIONS = [
    ("G", "grounded_executable",
     "An exit action (hold/reduce/stop/refer/admit/reassess) that the passage supports."),
    ("P", "grounded_not_exit", "It is supported by the passage but it is not an exit action."),
    ("F", "fabricated", "The passage does not support this exit action."),
    ("U", "unclear", "The passage is too vague to decide."),
]
EXCEPTION_OPTIONS = [
    ("E", "exception", "This is an exception/contraindication that limits the recommendation."),
    ("B", "background", "This is background or evidence, not a condition of the recommendation."),
    ("N", "not_relevant", "This is about another recommendation or population."),
    ("U", "unclear", "Cannot decide from the passage."),
]
MERGE_OPTIONS = [
    ("S", "same_rule", "Same conditions and conclusion; removing one is safe."),
    ("A", "stronger", "One rule is stronger (narrower population); removing one loses meaning."),
    ("W", "weaker", "One rule is weaker (broader population); removing one loses meaning."),
    ("D", "different", "Different rules; must not merge."),
    ("U", "unclear", "Cannot decide from the two passages."),
]
CONFLICT_OPTIONS = [
    ("K", "correct_classification",
     "The stated population relation / contradiction labels follow from the two passages."),
    ("W", "wrong_classification",
     "The stated classification contradicts the two passages."),
    ("N", "no_resolution", "The system only classified the pair; it gave no executable resolution."),
    ("U", "unclear", "The passages are too vague to decide."),
]


def _ask(job: dict, judge: Judge) -> tuple[str, dict]:
    action = job["action"]
    passage = job.get("passage") or ""
    if action in {"rename_head", "rename_var"}:
        state = (f'GUIDELINE PASSAGE:\n"""\n{passage}\n"""\n\n'
                 f'OLD NAME: {job["before"]}\nNEW NAME: {job["after"]}')
        q = "Is the new decision name equivalent to the old one for this rule?"
        opts, sysmsg = RENAME_OPTIONS, "You audit a rename of a clinical decision name."
    elif action == "add_condition":
        state = (f'GUIDELINE PASSAGE:\n"""\n{passage}\n"""\n\n'
                 f'ADDED CONDITION: {job["after"]}\nEVIDENCE CLAIMED: {job["evidence"]}')
        q = "Does the passage explicitly require this condition for this recommendation?"
        opts, sysmsg = COND_OPTIONS, "You audit a condition added to a clinical rule."
    elif action == "set_exception":
        state = (f'GUIDELINE PASSAGE:\n"""\n{passage}\n"""\n\n'
                 f'CLAIMED EXCEPTION: {job["after"]}')
        q = "Is the claimed sentence really an exception or contraindication of this recommendation?"
        opts, sysmsg = EXCEPTION_OPTIONS, "You audit an exception attached to a clinical rule."
    elif action == "merge_rule":
        extra = job.get("extra") or {}
        state = (f'PASSAGE OF KEPT RULE:\n"""\n{passage}\n"""\n\n'
                 f'PASSAGE OF REMOVED RULE:\n"""\n{extra.get("removed_text", "")}\n"""')
        q = "Are the two rules the same rule, so that removing one is safe?"
        opts, sysmsg = MERGE_OPTIONS, "You audit a rule merge in a clinical decision graph."
    elif action == "add_edge":
        state = (f'GUIDELINE PASSAGE:\n"""\n{passage}\n"""\n\n'
                 f'ADDED RULE: {job["after"]}\nEVIDENCE CLAIMED: {job["evidence"]}')
        q = "Is this added exit action grounded in the passage and executable?"
        opts, sysmsg = EXIT_OPTIONS, "You audit a safe-exit rule added to a clinical graph."
    elif action == "classify_conflict":
        extra = job.get("extra") or {}
        if not passage:
            return job["id"], {"skip": True}
        state = (f'RULE A VALUE: {job["before"]}\nRULE B VALUE: {job["after"]}\n'
                 f'SYSTEM CLAIM: {job["label"]}\n\n'
                 f'PASSAGE A:\n"""\n{extra.get("passage_a") or passage}\n"""\n\n'
                 f'PASSAGE B:\n"""\n{extra.get("passage_b") or ""}\n"""')
        q = "Does the stated resolution follow from the two source recommendations?"
        opts, sysmsg = CONFLICT_OPTIONS, "You audit a conflict resolution claim."
    else:
        return job["id"], {"skip": True}

    res = judge.ask(task=f"edit_{action}", system=job.get("method", "?"),
                    anchor_id=job["id"], state=state, question=q,
                    instructions=sysmsg + " Output JSON only.", options=opts)
    code, key = judge.label_of(res["content"], opts)
    return job["id"], {"code": code, "label": key,
                        "evidence": (res["content"] or {}).get("evidence", ""),
                        "reason": (res["content"] or {}).get("reason", "")}


def _load(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows


def _wilson(k: int, n: int) -> tuple[float | None, float | None]:
    """Wilson 95% 区间；小样本时比直接报点估计诚实。"""
    if n <= 0:
        return None, None
    p = k / n
    z = 1.96
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _score(action: str, label: str) -> str:
    """把标签压成 correct / neutral / harmful / abstain。"""
    if label in {"unclear", "error", ""}:
        return "abstain"
    if action in {"rename_head", "rename_var"}:
        return "correct" if label == "same" else "harmful"
    if action == "add_condition":
        return {"required": "correct", "mentioned_only": "neutral"}.get(label, "harmful")
    if action == "add_edge":
        return {"grounded_executable": "correct", "grounded_not_exit": "neutral"}.get(label, "harmful")
    if action == "set_exception":
        return {"exception": "correct", "background": "neutral"}.get(label, "harmful")
    if action == "merge_rule":
        return "correct" if label == "same_rule" else "harmful"
    if action == "classify_conflict":
        return {"correct_classification": "correct",
                "no_resolution": "neutral"}.get(label, "harmful")
    return "neutral"


def evaluate(methods: list[str], n: int, workers: int) -> dict:
    judge = Judge(JudgeSettings.from_env())
    jobs: list[dict] = []
    for method in methods:
        rows = _load(config.OUT_DIR / f"edits.{method}.jsonl")
        by_action: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_action[r["action"]].append(r)
        for action, items in by_action.items():
            if action not in {"rename_head", "rename_var", "add_condition",
                              "add_edge", "set_exception", "merge_rule",
                              "classify_conflict"}:
                continue
            jobs.extend(_evenly(items, n))

    print(f"待评判编辑 {len(jobs)} 条", flush=True)
    results: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_ask, job, judge): job for job in jobs}
        for fut in as_completed(futs):
            job = futs[fut]
            try:
                eid, info = fut.result()
            except Exception as exc:  # noqa: BLE001
                eid, info = job["id"], {"code": "error", "label": "error", "reason": str(exc)[:120]}
            results[eid] = info

    agg: dict = {}
    for method in methods:
        rows = _load(config.OUT_DIR / f"edits.{method}.jsonl")
        per_action: dict[str, Counter] = defaultdict(Counter)
        totals: Counter = Counter()
        for r in rows:
            totals[r["action"]] += 1
            if r["id"] not in results:
                continue
            info = results[r["id"]]
            if info.get("skip"):
                continue
            bucket = _score(r["action"], info.get("label", ""))
            per_action[r["action"]][bucket] += 1
        method_out = {}
        for action, cnt in per_action.items():
            total = sum(cnt.values())
            lo, hi = _wilson(cnt["correct"], total)
            hlo, hhi = _wilson(cnt["harmful"], total)
            method_out[action] = {
                "n_total": totals[action],
                "n_judged": total,
                "coverage": round(total / totals[action], 4) if totals[action] else None,
                "correct": cnt["correct"],
                "neutral": cnt["neutral"],
                "harmful": cnt["harmful"],
                "abstain": cnt["abstain"],
                "precision": round(cnt["correct"] / total, 4) if total else None,
                "precision_ci95": [lo, hi],
                "harmful_rate": round(cnt["harmful"] / total, 4) if total else None,
                "harmful_rate_ci95": [hlo, hhi],
                "abstain_rate": round(cnt["abstain"] / total, 4) if total else None,
                "raw_labels": dict(cnt),
            }
        agg[method] = method_out
    return {"jobs": len(jobs), "calls": judge.calls, "results": results, "summary": agg}


def render(out: dict) -> str:
    lines = ["# 编辑级评判（后处理动作）\n"]
    lines.append("只判后处理真正做出的编辑；整图指标不再承担主结论。\n")
    lines.append(f"- 判定调用 {out.get('calls')} 次\n")
    lines.append("| 方法 | 动作 | 总数 | 已判 | 覆盖 | 正确 | 中性 | 有害 | 弃权 | 精确率 (95%CI) | 有害率 (95%CI) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for method, actions in (out.get("summary") or {}).items():
        for action, s in actions.items():
            pci = s.get("precision_ci95") or [None, None]
            hci = s.get("harmful_rate_ci95") or [None, None]
            lines.append(
                f"| {method} | {action} | {s.get('n_total')} | {s['n_judged']} | "
                f"{s.get('coverage')} | {s['correct']} | {s['neutral']} | {s['harmful']} | "
                f"{s['abstain']} | {s['precision']} [{pci[0]}, {pci[1]}] | "
                f"{s['harmful_rate']} [{hci[0]}, {hci[1]}] |"
            )
    lines.append("")
    lines.append("## 读法\n")
    lines.append(
        "1. **精确率**只看“这条编辑对不对”；**有害率**是让图变差的编辑占比，"
        "论文里应该主报有害率低，而不是只报改了多少条。\n"
        "2. **中性**表示编辑没有证据支持但也没有明显危害（例如只把背景信息写成前件），"
        "单列出来，不要并进正确率。\n"
        "3. 每个方法的分母是它**实际做出的编辑数**；两种方法的分母不同，"
        "所以先看各自的有害率，再用预注册问题清单算召回。\n"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    p = argparse.ArgumentParser(prog="python main.py edit-eval")
    p.add_argument("--methods", nargs="+", default=["deterministic", "nlp"])
    p.add_argument("--n", type=int, default=30, help="每个动作抽多少条，默认 30")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--json", default=str(config.OUT_DIR / "edit_eval.json"))
    p.add_argument("--md", default=str(config.OUT_DIR / "edit_eval.md"))
    args = p.parse_args(argv)

    out = evaluate(args.methods, args.n, args.workers)
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    md = render(out)
    Path(args.md).write_text(md, encoding="utf-8")
    print(md, flush=True)
    print(f"\nJSON: {args.json}\nMD: {args.md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
