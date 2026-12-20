# -*- coding: utf-8 -*-
"""200 道合成疑难题：LLM Judge 评测入口（Unsloth 千问4 35B，关闭 Reasoning）。"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from tqdm import tqdm

from .公共 import (
    BENCH_OUT_DIR, DATA_PATH, SYSTEMS, load_questions, parse_system_list,
    read_jsonl_last, save_json,
)
from .模型 import UnslothJudge
from .指标 import build_report, compute_metrics, judge_predictions, render_markdown


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python main.py 基准评测",
        description="200 题五系统 LLM Judge 评测（Judge 使用 Unsloth，reasoning_effort=none）",
    )
    ap.add_argument("--input", default=str(DATA_PATH), help="题库 JSON，默认 data/疑难评测pilot_200题.json")
    ap.add_argument("--pred-dir", default=str(BENCH_OUT_DIR), help="推理输出目录，默认 out/基准200")
    ap.add_argument("--systems", default="all", help="all 或逗号分隔的系统 id")
    ap.add_argument("--out", default=None, help="报告 JSON 路径，默认 <pred-dir>/评测报告.json")
    ap.add_argument("--markdown", default=None, help="报告 Markdown 路径，默认 <pred-dir>/评测报告.md")
    ap.add_argument("--judge", choices=["llm"], default="llm", help="答案裁判方式（仅 llm；Unsloth 关闭 Reasoning）")
    ap.add_argument("--judge-workers", type=int, default=4, help="LLM Judge 并发数，默认 4")
    ap.add_argument("--limit", type=int, default=None, help="只评测前 N 题（冒烟测试）")
    ap.add_argument("--ids", default=None, help="只评测指定题号")
    ap.add_argument("--no-cache", action="store_true", help="禁用 Judge 磁盘缓存")
    args = ap.parse_args(argv)

    pred_dir = Path(args.pred_dir).resolve()
    out_json = Path(args.out).resolve() if args.out else pred_dir / "评测报告.json"
    out_md = Path(args.markdown).resolve() if args.markdown else pred_dir / "评测报告.md"
    raw_data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    qmeta = raw_data.get("meta") if isinstance(raw_data, dict) else {}
    questions = load_questions(args.input, limit=args.limit, ids=args.ids)
    if not questions:
        print(json.dumps({"error": "没有可评测的题目"}, ensure_ascii=False))
        return 1
    wanted = parse_system_list(args.systems)

    judge = UnslothJudge(use_cache=not args.no_cache)
    judge_t0 = time.time()
    systems_metrics: dict[str, dict] = {}
    system_rows: dict[str, list[dict]] = {}
    missing: list[str] = []
    for sid in wanted:
        pred_path = pred_dir / f"推理_{sid}.jsonl"
        if not pred_path.exists():
            print(f"[跳过] 缺少预测文件：{pred_path}", flush=True)
            missing.append(sid)
            continue
        predictions = read_jsonl_last(pred_path)
        label = SYSTEMS[sid]["label"]
        print(f"\n=== LLM Judge: {label}（{sid}） 预测 {len(predictions)} 题 / 评测 {len(questions)} 题 ===", flush=True)
        bar = tqdm(total=len(questions), desc=f"裁判·{label}", unit="题", dynamic_ncols=True, leave=True)
        lock = threading.Lock()

        def progress_cb() -> None:
            with lock:
                bar.update(1)

        try:
            rows = judge_predictions(
                sid, questions, predictions, judge=judge, judge_mode=args.judge,
                workers=max(1, int(args.judge_workers)), progress_cb=progress_cb,
            )
        finally:
            bar.close()
        m = compute_metrics(rows)
        systems_metrics[sid] = m
        system_rows[sid] = rows
        print(
            f"[{sid}] n={m.get('n')} AnswerErr={m.get('answer_error_rate'):.3f} "
            f"ExecErr={m.get('executable_error_rate'):.3f} "
            f"SafeExit={m.get('safe_exit_rate')} Audit={m.get('audit_trail_completeness'):.3f}",
            flush=True,
        )

    if not systems_metrics:
        print(json.dumps({"error": "没有找到任何可评测的预测文件", "missing_systems": missing}, ensure_ascii=False))
        return 1

    pred_meta = {}
    run_meta_path = pred_dir / "运行元信息.json"
    if run_meta_path.exists():
        try:
            pred_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
        except Exception:
            pred_meta = {}
    pred_meta["judge_elapsed_seconds"] = round(time.time() - judge_t0, 1)
    report = build_report(
        systems_metrics=systems_metrics,
        system_rows=system_rows,
        question_meta=qmeta,
        judge_stats=judge.stats(),
        prediction_meta=pred_meta,
    )
    if missing:
        report["meta"]["missing_systems"] = missing
    save_json(out_json, report)
    md = render_markdown(report)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    # 显式使用 LF，避免部分 Markdown 预览器把 CRLF 误当作同一段内换行
    out_md.write_text(md, encoding="utf-8", newline="\n")
    print(f"\n评测报告已写入：\n  {out_json}\n  {out_md}", flush=True)
    if missing:
        print(f"注意：以下系统缺少预测文件未纳入报告：{missing}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
