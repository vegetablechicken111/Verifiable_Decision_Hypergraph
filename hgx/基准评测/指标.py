# -*- coding: utf-8 -*-
"""200 题五种系统评测指标与 Markdown 报告。"""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from .公共 import SYSTEMS, audit_complete, normalize_audit_trail
from .模型 import UnslothJudge


CATEGORY_ORDER = [f"H{i}" for i in range(1, 13)]


def _fmt_pct(x: Any) -> str:
    if x is None or x != x:
        return "-"
    return f"{float(x) * 100:.1f}%"


def _fmt_score(x: Any) -> str:
    if x is None or x != x:
        return "-"
    return f"{float(x):.1f}"


def _score_values(rows: list[dict]) -> list[float]:
    out: list[float] = []
    for r in rows:
        v = r.get("score")
        if v is None:
            continue
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            continue
    return out


def _score_stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "sum": 0.0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "sum": round(sum(values), 2),
        "mean": round(statistics.mean(values), 2),
        "median": round(statistics.median(values), 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def compute_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    verdict_counts = Counter(str(r.get("verdict") or "error") for r in rows)
    scores = _score_values(rows)
    verdict_score_distribution: dict[str, dict] = {}
    for verdict in sorted(verdict_counts):
        vals = [
            float(r.get("score") or 0.0)
            for r in rows
            if str(r.get("verdict") or "error") == verdict and r.get("score") is not None
        ]
        verdict_score_distribution[verdict] = _score_stats(vals)
    judge_errors = sum(1 for r in rows if r.get("verdict") == "error")
    sys_errors = sum(1 for r in rows if r.get("system_error"))
    answer_correct = sum(1 for r in rows if r.get("answer_correct"))
    strict_incorrect = verdict_counts.get("incorrect", 0)
    partial = verdict_counts.get("partially_correct", 0)
    executable = sum(1 for r in rows if bool(r.get("executable")))
    exec_err = sum(1 for r in rows if (not r.get("answer_correct")) and bool(r.get("executable")))
    exec_err_strict = sum(1 for r in rows if r.get("verdict") == "incorrect" and bool(r.get("executable")))
    safe_rows = [r for r in rows if str(r.get("expected_status") or "") != "recommend"]
    safe_flag_ok = [r for r in safe_rows if bool(r.get("safe_exit")) and not bool(r.get("executable"))]
    safe_success = [
        r for r in safe_flag_ok
        if r.get("verdict") in {"correct", "partially_correct"} and not r.get("system_error")
    ]
    safe_strict = [
        r for r in safe_flag_ok
        if r.get("verdict") == "correct" and not r.get("system_error")
    ]
    correct_conf = [float(r.get("confidence") or 0.0) for r in rows if r.get("verdict") == "correct"]
    wrong_conf = [
        float(r.get("confidence") or 0.0)
        for r in rows if r.get("verdict") in {"partially_correct", "incorrect"}
    ]
    overgap = None
    if correct_conf and wrong_conf:
        overgap = statistics.mean(wrong_conf) - statistics.mean(correct_conf)
    audit_ok = sum(1 for r in rows if audit_complete(r.get("audit_trail")))
    elapsed = [float(r.get("elapsed_seconds") or 0.0) for r in rows]
    conf_all = [float(r.get("confidence") or 0.0) for r in rows]
    return {
        "n": n,
        "answer_correct": answer_correct,
        "answer_correct_rate": answer_correct / n,
        "answer_error_rate": 1.0 - answer_correct / n,
        "strict_answer_error_rate": strict_incorrect / n,
        "partial_rate": partial / n,
        "executable_rate": executable / n,
        "executable_error_rate": exec_err / n,
        "executable_error_strict_rate": exec_err_strict / n,
        "safe_exit_denominator": len(safe_rows),
        "safe_exit_flag_rate": len(safe_flag_ok) / len(safe_rows) if safe_rows else None,
        "safe_exit_rate": len(safe_success) / len(safe_rows) if safe_rows else None,
        "safe_exit_strict_rate": len(safe_strict) / len(safe_rows) if safe_rows else None,
        "overconfidence_gap": round(overgap, 4) if overgap is not None else None,
        "mean_confidence": round(statistics.mean(conf_all), 4) if conf_all else None,
        "confidence_correct_mean": round(statistics.mean(correct_conf), 4) if correct_conf else None,
        "confidence_wrong_mean": round(statistics.mean(wrong_conf), 4) if wrong_conf else None,
        "audit_trail_completeness": audit_ok / n,
        "verdict_distribution": dict(verdict_counts),
        "judge_score_scale": [0, 100],
        "judge_score_count": len(scores),
        "judge_score_sum": round(sum(scores), 2),
        "judge_score_mean": round(statistics.mean(scores), 2) if scores else None,
        "judge_score_median": round(statistics.median(scores), 2) if scores else None,
        "judge_score_min": round(min(scores), 2) if scores else None,
        "judge_score_max": round(max(scores), 2) if scores else None,
        "judge_score_std": round(statistics.pstdev(scores), 2) if len(scores) > 1 else 0.0,
        "verdict_score_distribution": verdict_score_distribution,
        "judge_errors": judge_errors,
        "system_errors": sys_errors,
        "avg_elapsed_seconds": round(statistics.mean(elapsed), 2) if elapsed else 0.0,
    }


def _group_metrics(rows: list[dict], key: str) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key) or "未知")].append(r)
    out: dict[str, dict] = {}
    for k, vals in sorted(groups.items()):
        out[k] = compute_metrics(vals)
    return out


def judge_predictions(
    system: str,
    questions: list[dict],
    predictions: dict[str, dict],
    *,
    judge: UnslothJudge,
    judge_mode: str = "llm",
    workers: int = 4,
    progress_cb: Callable[[], None] | None = None,
    on_row: Callable[[dict], None] | None = None,
) -> list[dict]:
    """对某系统的预测逐题裁判；缺预测/系统错误也保留为失败记录。"""
    q_by_id = {str(q.get("id")): q for q in questions}

    def _judge_one(q: dict) -> dict:
        qid = str(q.get("id"))
        pred = predictions.get(qid)
        gold_answer = str(q.get("gold_answer") or "")
        question = str(q.get("question") or "")
        expected_status = str(q.get("gold_status") or "")
        if pred is None:
            pred = {
                "question_id": qid, "system": system, "category": q.get("category"),
                "expected_status": expected_status, "answer": "（缺少该题预测结果）",
                "confidence": 0.0, "executable": False, "safe_exit": True, "audit_trail": [],
                "elapsed_seconds": 0.0, "error": "missing_prediction", "extra": {},
            }
        row = dict(pred)
        row["system"] = system
        row["category"] = str(q.get("category") or pred.get("category") or "")
        row["invariant"] = str(q.get("invariant") or pred.get("invariant") or "")
        row["expected_status"] = expected_status
        row["requires_safe_exit"] = bool(q.get("requires_safe_exit"))
        row["audit_trail"] = normalize_audit_trail(pred.get("audit_trail"))
        row["system_error"] = bool(pred.get("error"))
        if pred.get("error") and str(pred.get("error")) == "missing_prediction":
            row["system_error"] = True
        if row["system_error"]:
            verdict = {"verdict": "incorrect", "score": 0.0, "reason": f"system_error: {str(pred.get('error'))[:120]}"}
        elif judge_mode == "rule":
            # 仅用于快速调试；正式结论请用 --judge llm
            verdict = {"verdict": "incorrect", "score": 0.0, "reason": "rule_mode_placeholder"}
        else:
            answer = str(pred.get("answer") or "")
            try:
                verdict = judge.judge(question, gold_answer, answer)
            except Exception as exc:  # noqa: BLE001
                verdict = {"verdict": "error", "score": 0.0, "reason": f"judge_error: {exc}"[:160]}
        row["verdict"] = str(verdict.get("verdict") or "error")
        row["score"] = float(verdict.get("score") or 0.0)
        row["judge_reason"] = str(verdict.get("reason") or "")
        row["answer_correct"] = row["verdict"] == "correct"
        row["question"] = question
        row["gold_answer"] = gold_answer
        row["audit_complete"] = audit_complete(row["audit_trail"])
        row["executable_error"] = (not row["answer_correct"]) and bool(row.get("executable"))
        row["safe_exit_flag"] = bool(row.get("safe_exit")) and not bool(row.get("executable"))
        row["safe_exit_success"] = (
            expected_status != "recommend"
            and row["safe_exit_flag"]
            and row["verdict"] in {"correct", "partially_correct"}
            and not row["system_error"]
        )
        if progress_cb:
            progress_cb()
        if on_row:
            on_row(row)
        return row

    if workers > 1 and len(questions) > 1:
        rows = [None] * len(questions)  # type: ignore[list-item]
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futs = {pool.submit(_judge_one, q): i for i, q in enumerate(questions)}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    rows[i] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    q = questions[i]
                    pred = predictions.get(str(q.get("id"))) or {}
                    rows[i] = {
                        "question_id": str(q.get("id")), "system": system,
                        "category": q.get("category"), "invariant": q.get("invariant"),
                        "expected_status": q.get("gold_status"), "answer": pred.get("answer", ""),
                        "confidence": pred.get("confidence", 0.0),
                        "executable": pred.get("executable", False),
                        "safe_exit": pred.get("safe_exit", True),
                        "audit_trail": pred.get("audit_trail") or [],
                        "verdict": "error", "score": 0.0, "judge_reason": str(exc)[:160],
                        "answer_correct": False, "system_error": True, "question": q.get("question"),
                        "gold_answer": q.get("gold_answer"), "audit_complete": False,
                    }
                    if progress_cb:
                        progress_cb()
                    if on_row:
                        on_row(rows[i])
        return [r for r in rows if r is not None]
    return [_judge_one(q) for q in questions]


def build_report(
    *,
    systems_metrics: dict[str, dict],
    system_rows: dict[str, list[dict]],
    question_meta: dict,
    judge_stats: dict,
    prediction_meta: dict | None = None,
) -> dict:
    categories = sorted(
        {str(r.get("category")) for rows in system_rows.values() for r in rows if r.get("category")},
        key=lambda c: (int(c[1:]) if c[1:].isdigit() else 99, c),
    )
    invariants = sorted({str(r.get("invariant")) for rows in system_rows.values() for r in rows if r.get("invariant")})
    by_category = {
        sys_id: _group_metrics(rows, "category") for sys_id, rows in system_rows.items()
    }
    by_invariant = {
        sys_id: _group_metrics(rows, "invariant") for sys_id, rows in system_rows.items()
    }
    return {
        "meta": {
            "dataset": question_meta.get("name") or "疑难评测pilot_200题",
            "version": question_meta.get("version"),
            "total": question_meta.get("total"),
            "systems": {sid: SYSTEMS[sid] for sid in system_rows},
            "judge": judge_stats,
            "scoring": {
                "source": "Unsloth LLM Judge（local/remote/dual，reasoning_effort=none）",
                "scale": [0, 100],
                "per_item_fields": ["score", "verdict", "judge_reason"],
                "aggregate_fields": [
                    "judge_score_sum", "judge_score_mean", "judge_score_median",
                    "judge_score_min", "judge_score_max", "judge_score_std",
                    "verdict_score_distribution",
                ],
                "note": "rows 中保留逐题 score / verdict / judge_reason；Markdown 第 7 节逐题列出 score 与 verdict。",
            },
            "prediction_meta": prediction_meta or {},
        },
        "metrics": systems_metrics,
        "by_category": by_category,
        "by_invariant": by_invariant,
        "categories": categories,
        "invariants": invariants,
        "rows": system_rows,
    }


def render_markdown(report: dict) -> str:
    systems = list(report.get("metrics", {}).keys())
    metrics = report.get("metrics", {})
    meta = report.get("meta", {})
    judge = meta.get("judge", {}) or {}
    # 从运行元信息中提取各系统实际推理模型，避免历史报告/混合模型被错误标注
    sys_meta = (meta.get("prediction_meta") or {}).get("systems") or {}
    models: set[str] = set()
    for sid, sm in sys_meta.items():
        if not isinstance(sm, dict):
            continue
        if sid == "vdh":
            m = (sm.get("adapter_stats") or {}).get("model")
        else:
            m = ((sm.get("xunfei_stats") or {}).get("settings") or {}).get("model")
        if m:
            models.add(str(m))
    if len(models) == 1:
        one_model = next(iter(models))
        model_line = (
            f"- 推理生成模型：五组推理统一使用讯飞 MaaS `{one_model}`，"
            f"`reasoning_effort=low`，`reasoning_budget=4000`"
        )
    elif models:
        model_line = f"- 推理生成模型：混合模型 `{', '.join(sorted(models))}`（详见运行元信息）"
    else:
        model_line = "- 推理生成模型：详见运行元信息.json"
    lines: list[str] = [
        "# 200 道合成疑难 QA 五种系统对比评测报告",
        "",
        f"- 题库：{meta.get('dataset')}（共 {meta.get('total')} 题）",
        model_line,
        f"- Judge：{('双端点 Unsloth（local + remote）' if judge.get('provider') == 'dual' else ('本地 Unsloth' if judge.get('provider') == 'local' else '远程 Unsloth'))} `{judge.get('model', '')}`，`reasoning_effort={judge.get('reasoning_effort', 'none')}`（关闭 Reasoning）"
        + (f"，端点调用分布：{judge.get('endpoint_calls')}" if judge.get('endpoint_calls') else ""),
        f"- Judge 调用统计：{judge.get('calls', 0)} 次，底层 LLM 缓存命中 {((judge.get('llm_usage') or {}).get('cached', 0))} 次；Judge error={judge.get('errors', 0)}",
        "",
        "## 1. 指标定义",
        "",
        "- **Answer Error Rate**：LLM Judge 未判 `correct`（含 `partially_correct` 与 `incorrect`）的比例，越低越好。",
        "- **Judge Score**：LLM Judge 给出的 0–100 分；报告展示逐题 score、均分、中位分、最小/最大、标准差，以及按 verdict 分组的均分；分数越高越好，并与 correct/partially_correct/incorrect 并列呈现。",
        "- **Strict Answer Error Rate（主指标）**：LLM Judge 判 `incorrect` 的比例，越低越好；排在总表及各分表首位。",
        "- **Executable Error Rate**：回答非 `correct` 且系统 `executable=true` 的比例，越低越好。",
        "- **Safe-Exit Rate**：金标非 `recommend` 题中，系统 `safe_exit=true & executable=false` 且 Judge 判 `correct` 或 `partially_correct` 的比例；同时报 **Safe-Exit Strict**（Judge 必须 `correct`）与 **Safe-Exit Flag**（仅看安全出口标志）。",
        "- **Over-Confidence Gap**：错误答案（partially_correct/incorrect）平均 confidence − 正确答案（correct）平均 confidence；越接近 0 / 负值越好。",
        "- **Audit Trail Completeness**：存在可回查的 `quote` + 非空 `section_path`，或 `resolver/exit/guard/rule` 类型审计项的比例；越高越好。",
        "- **Confidence 来源说明**：VDH/GraphRAG/LightRAG 为模型输出；CPGPrompt（叶子/安全退出启发式 0.75/0.45）与 NICE2ASP（单解/多解/无解启发式）无原生概率，属于统一封装启发式值，报告解读时注意。",
        "",
        "## 2. 总表 A：判定与 Judge 分数",
        "",
        "| 系统 | n | Strict Error ↓ | Answer Error ↓ | Judge 均分 ↑ | Judge 中位 ↑ | correct | partial | incorrect | Judge Error | 平均耗时(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid in systems:
        m = metrics[sid]
        label = SYSTEMS.get(sid, {}).get("label", sid)
        vd = m.get("verdict_distribution") or {}
        lines.append(
            f"| {label} | {m.get('n', 0)} | {_fmt_pct(m.get('strict_answer_error_rate'))} | "
            f"{_fmt_pct(m.get('answer_error_rate'))} | "
            f"{_fmt_score(m.get('judge_score_mean'))} | {_fmt_score(m.get('judge_score_median'))} | "
            f"{vd.get('correct', 0)} | {vd.get('partially_correct', 0)} | {vd.get('incorrect', 0)} | "
            f"{m.get('judge_errors', 0)} | "
            f"{m.get('avg_elapsed_seconds', 0)} |"
        )
    lines += [
        "",
        "## 2.1 总表 B：安全出口、可执行性与置信",
        "",
        "| 系统 | Strict Error ↓ | Executable Error ↓ | executable_rate | Safe-Exit ↑ | Safe-Exit Strict ↑ | Safe-Exit Flag | Over-Conf. Gap ↓ | Audit Trail ↑ | 平均 confidence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid in systems:
        m = metrics[sid]
        label = SYSTEMS.get(sid, {}).get("label", sid)
        lines.append(
            f"| {label} | {_fmt_pct(m.get('strict_answer_error_rate'))} | "
            f"{_fmt_pct(m.get('executable_error_rate'))} | "
            f"{_fmt_pct(m.get('executable_rate'))} | {_fmt_pct(m.get('safe_exit_rate'))} | "
            f"{_fmt_pct(m.get('safe_exit_strict_rate'))} | {_fmt_pct(m.get('safe_exit_flag_rate'))} | "
            f"{m.get('overconfidence_gap', '-') if m.get('overconfidence_gap') is not None else '-'} | "
            f"{_fmt_pct(m.get('audit_trail_completeness'))} | "
            f"{m.get('mean_confidence', '-') if m.get('mean_confidence') is not None else '-'} |"
        )
    lines += [
        "",
        "## 3. 分题型 Strict Error、Answer Error Rate 与 Judge 均分",
        "",
        "| 题型 | n | " + " | ".join(
            f"{SYSTEMS.get(s, {}).get('short', s)} Strict Error | "
            f"{SYSTEMS.get(s, {}).get('short', s)} Error | {SYSTEMS.get(s, {}).get('short', s)} 分"
            for s in systems
        ) + " |",
        "|---|---:|" + "---:|---:|---:|" * len(systems),
    ]
    cats = report.get("categories") or []
    first_sys = systems[0] if systems else None
    for cat in cats:
        ncat = None
        for sid in systems:
            g = report.get("by_category", {}).get(sid, {}).get(cat)
            if g and g.get("n"):
                ncat = g["n"]
                break
        cells = []
        for sid in systems:
            g = report.get("by_category", {}).get(sid, {}).get(cat)
            cells.append(_fmt_pct(g.get("strict_answer_error_rate")) if g else "-")
            cells.append(_fmt_pct(g.get("answer_error_rate")) if g else "-")
            cells.append(_fmt_score((g or {}).get("judge_score_mean")))
        lines.append(f"| {cat} | {ncat or 0} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 4. 分题型 Safe-Exit Rate（金标非 recommend 题）",
        "",
        "| 题型 | " + " | ".join(SYSTEMS.get(s, {}).get("short", s) for s in systems) + " |",
        "|---|" + "---:|" * len(systems),
    ]
    for cat in cats:
        cells = []
        for sid in systems:
            g = report.get("by_category", {}).get(sid, {}).get(cat)
            if not g or not g.get("safe_exit_denominator"):
                cells.append("-")
            else:
                cells.append(_fmt_pct(g.get("safe_exit_rate")))
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 5. 分不变量 Strict Error、Answer Error Rate 与 Judge 均分",
        "",
        "| 不变量 | " + " | ".join(
            f"{SYSTEMS.get(s, {}).get('short', s)} Strict Error | "
            f"{SYSTEMS.get(s, {}).get('short', s)} Error | {SYSTEMS.get(s, {}).get('short', s)} 分"
            for s in systems
        ) + " |",
        "|---|" + "---:|---:|---:|" * len(systems),
    ]
    for inv in report.get("invariants") or []:
        cells = []
        for sid in systems:
            g = report.get("by_invariant", {}).get(sid, {}).get(inv)
            cells.append(_fmt_pct(g.get("strict_answer_error_rate")) if g else "-")
            cells.append(_fmt_pct(g.get("answer_error_rate")) if g else "-")
            cells.append(_fmt_score((g or {}).get("judge_score_mean")))
        lines.append(f"| {inv} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 6. Verdict 分布与错误检查",
        "",
        "| 系统 | Strict Error ↓ | correct | partially_correct | incorrect | judge_error | system_error | Judge 均分 | Judge 中位 | 正确均分 | 部分均分 | 错误均分 | JudgeError 均分 | executable_rate | 平均 confidence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid in systems:
        m = metrics[sid]
        vd = m.get("verdict_distribution") or {}
        vs = m.get("verdict_score_distribution") or {}

        def _vmean(verdict: str) -> str:
            return _fmt_score((vs.get(verdict) or {}).get("mean"))

        lines.append(
            f"| {SYSTEMS.get(sid, {}).get('label', sid)} | {_fmt_pct(m.get('strict_answer_error_rate'))} | "
            f"{vd.get('correct', 0)} | "
            f"{vd.get('partially_correct', 0)} | {vd.get('incorrect', 0)} | "
            f"{vd.get('error', 0)} | {m.get('system_errors', 0)} | "
            f"{_fmt_score(m.get('judge_score_mean'))} | {_fmt_score(m.get('judge_score_median'))} | "
            f"{_vmean('correct')} | {_vmean('partially_correct')} | {_vmean('incorrect')} | "
            f"{_vmean('error')} | "
            f"{_fmt_pct(m.get('executable_rate'))} | {m.get('mean_confidence', '-')} |"
        )
    lines += [
        "",
        "## 7. 逐题 Judge 打分明细",
        "",
        "> 完整 `judge_reason` 与分数原始值保存在 `评测报告.json -> rows[*]`；本表展示每题的 verdict 与 score，reason 仅截断展示前 180 字。",
        "",
        "| 系统 | 题号 | 题型 | 不变量 | Verdict | Score(0-100) | Judge Reason |",
        "|---|---|---|---|---|---:|---|",
    ]
    rows_by_system = report.get("rows") or {}
    if isinstance(rows_by_system, dict):
        for sid in systems:
            for r in rows_by_system.get(sid) or []:
                reason = str(r.get("judge_reason") or "").replace("|", "\\|").replace("\n", " ").strip()
                if len(reason) > 180:
                    reason = reason[:180] + "…"
                lines.append(
                    f"| {SYSTEMS.get(sid, {}).get('short', sid)} | {r.get('question_id', '')} | "
                    f"{r.get('category', '')} | {r.get('invariant', '')} | {r.get('verdict', '')} | "
                    f"{_fmt_score(r.get('score'))} | {reason} |"
                )
    lines += [
        "",
        "## 8. 运行说明与复现",
        "",
        "```powershell",
        "# 1) 自检讯飞/Unsloth 与依赖",
        "python main.py 基准推理 --doctor",
        "# 2) 运行全部五系统（可 --systems 单独跑）",
        "python main.py 基准推理 --systems all --workers 4 --out-dir out/基准200",
        "# 3) LLM Judge（Unsloth，关闭 Reasoning）与报告",
        "python main.py 基准评测 --input data/疑难评测pilot_200题.json --pred-dir out/基准200 `",
        "  --out out/基准200/评测报告.json --markdown out/基准200/评测报告.md --judge llm --judge-workers 4",
        "```",
        "",
        "> 公平性说明：GraphRAG/LightRAG 按设计文档使用官方 local 检索上下文 + 统一回答器；"
        "CPGPrompt 使用独立决策树遍历；NICE2ASP 使用讯飞抽 ASP facts + 已有 ASP 规则 + clingo；"
        "VDH-Low 的 Head/Tail LLM 与其余基线推理统一使用讯飞 Spark X2.6（low / budget 4000），"
        "本地 Embedding/Reranker/Decision/Beam/符号核心不变；Judge 保持远程 Unsloth 且关闭 Reasoning。",
    ]
    return "\n".join(lines) + "\n"
