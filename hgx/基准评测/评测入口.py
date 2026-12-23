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


def _read_run_meta(directory: Path) -> dict:
    path = directory / "运行元信息.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _question_ids(path: Path) -> list[str]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("questions") if isinstance(raw, dict) else raw
    if not isinstance(rows, list):
        return []
    return [str(row.get("id")) for row in rows if isinstance(row, dict) and row.get("id")]


def _resolve_input_path(pred_dir: Path, explicit_input: str | None) -> tuple[Path, str]:
    """确定评测题库：显式 --input > 运行元信息.input > 按预测题号匹配 data/疑难评测pilot_*题.json。"""
    if explicit_input:
        return Path(explicit_input).resolve(), "命令行 --input"

    run_meta = _read_run_meta(pred_dir)
    recorded = str(run_meta.get("input") or "").strip()
    if recorded:
        recorded_path = Path(recorded)
        if not recorded_path.is_absolute():
            recorded_path = (pred_dir / recorded_path).resolve()
        if recorded_path.exists():
            return recorded_path.resolve(), "运行元信息.json"

    pred_ids: set[str] = set()
    for pred_path in sorted(pred_dir.glob("推理_*.jsonl")):
        try:
            pred_ids.update(read_jsonl_last(pred_path).keys())
        except Exception:  # noqa: BLE001
            continue

    candidates: list[tuple[int, int, Path]] = []
    for dataset in sorted(DATA_PATH.parent.glob("疑难评测pilot_*题.json")):
        try:
            ids = _question_ids(dataset)
        except Exception:  # noqa: BLE001
            continue
        if not ids:
            continue
        overlap = len(pred_ids.intersection(ids))
        if overlap > 0:
            # 优先匹配题号覆盖多且总题数接近预测题数的题库
            candidates.append((overlap, -abs(len(ids) - len(pred_ids)), dataset))
    if candidates:
        candidates.sort(key=lambda x: (-x[0], -x[1]))
        chosen = candidates[0][2].resolve()
        return chosen, "按预测题号自动匹配"
    return DATA_PATH.resolve(), "默认 200 题"


def _resolve_prediction_path(
    sid: str, pred_dir: Path, questions: list[dict]
) -> tuple[Path | None, str]:
    """先找 pred_dir，再从 out/ 下其他目录找一个题号匹配的同类预测文件。

    例如原始 VDH 1000 题在 out/基准1000/推理_vdh.jsonl，而消融实验在
    out/消融实验/；评测时自动复用原始 VDH，避免只拿消融组之间互相比较。
    """
    primary = pred_dir / f"推理_{sid}.jsonl"
    if primary.exists():
        return primary, "pred_dir"
    qids = {str(q.get("id")) for q in questions if isinstance(q, dict) and q.get("id")}
    if not qids:
        return None, ""
    candidates: list[tuple[float, int, str, Path]] = []
    for path in sorted(pred_dir.parent.glob(f"*/推理_{sid}.jsonl")):
        if path.resolve() == primary.resolve() or not path.is_file():
            continue
        try:
            preds = read_jsonl_last(path)
        except Exception:  # noqa: BLE001
            continue
        if not preds:
            continue
        overlap = len(qids.intersection(preds.keys()))
        coverage = overlap / max(1, len(qids))
        if coverage >= 0.9:
            # 同 coverage 下优先总题数最接近评测题集的（1000 题不选 200 题）
            candidates.append((coverage, -abs(len(preds) - len(qids)), str(path), path))
    if not candidates:
        return None, ""
    candidates.sort(key=lambda x: (-x[0], -x[1], x[2]))
    chosen = candidates[0][3].resolve()
    return chosen, "fallback"


def _merge_fallback_meta(
    pred_meta: dict, prediction_sources: dict[str, str], pred_dir: Path
) -> None:
    """把回退目录的 systems 元信息并入报告，避免 VDH 被标成“无运行信息”。"""
    systems = pred_meta.setdefault("systems", {})
    for sid, path_str in prediction_sources.items():
        path = Path(path_str)
        if path.parent.resolve() == pred_dir.resolve():
            continue
        meta = _read_run_meta(path.parent).get("systems") or {}
        item = meta.get(sid) if isinstance(meta, dict) else None
        if isinstance(item, dict):
            systems[sid] = item


def _load_report_json(path: Path, cache: dict[Path, dict | None]) -> dict | None:
    key = path.resolve()
    if key in cache:
        cached = cache[key]
        return cached
    value: dict | None = None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        value = data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        value = None
    cache[key] = value
    return value


def _rows_match_predictions(
    rows: object, predictions: dict[str, dict], target_ids: set[str]
) -> bool:
    if not isinstance(rows, list) or not target_ids:
        return False
    by_qid: dict[str, dict] = {}
    for row in rows:
        if isinstance(row, dict):
            qid = str(row.get("question_id") or row.get("id") or "")
            if qid:
                by_qid[qid] = row
    if not target_ids.issubset(by_qid):
        return False
    valid_verdicts = {"correct", "partially_correct", "incorrect"}
    for qid in target_ids:
        row = by_qid[qid]
        pred = predictions.get(qid)
        if pred is None:
            return False
        if str(row.get("verdict") or "") not in valid_verdicts:
            return False
        if row.get("score") is None:
            return False
        # 必须确认旧评分对应的是同一份预测内容，避免 VDH 重跑后误用旧分
        if str(pred.get("answer") or "") != str(row.get("answer") or ""):
            return False
        if bool(pred.get("executable")) != bool(row.get("executable")):
            return False
        if bool(pred.get("safe_exit")) != bool(row.get("safe_exit")):
            return False
    return True


def _find_reusable_system_rows(
    sid: str,
    pred_dir: Path,
    questions: list[dict],
    predictions: dict[str, dict],
    report_cache: dict[Path, dict | None],
) -> tuple[list[dict] | None, Path | None]:
    """从已有评测报告里复用某个系统的完整逐题评分。

    扫描 pred_dir 及其同级目录的 ``评测报告.json``，要求：
    * 报告里 rows[sid] 覆盖本次要评的全部题号；
    * 每行的 verdict/score 有效，且不是 judge error；
    * 旧行的 answer/executable/safe_exit 与当前预测文件逐题一致。
    """
    qids = {str(q.get("id")) for q in questions if isinstance(q, dict) and q.get("id")}
    if not qids:
        return None, None
    candidates: list[Path] = []
    own = pred_dir / "评测报告.json"
    if own.exists():
        candidates.append(own)
    for path in sorted(pred_dir.parent.glob("*/评测报告.json")):
        resolved = path.resolve()
        if path.is_file() and all(resolved != c.resolve() for c in candidates):
            candidates.append(path)
    matched: list[tuple[int, int, str, list[dict], Path]] = []
    for path in candidates:
        report = _load_report_json(path, report_cache)
        if not report:
            continue
        rows = (report.get("rows") or {}).get(sid)
        if _rows_match_predictions(rows, predictions, qids):
            assert isinstance(rows, list)
            same_dir = 0 if path.parent.resolve() == pred_dir.resolve() else 1
            matched.append((abs(len(rows) - len(qids)), same_dir, str(path), rows, path))
    if not matched:
        return None, None
    matched.sort(key=lambda x: (x[0], x[1], x[2]))
    chosen = matched[0]
    return chosen[3], chosen[4].resolve()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python main.py 基准评测",
        description="疑难评测集 LLM Judge 评测（Judge 支持 local/remote/dual Unsloth，reasoning_effort=none）",
    )
    ap.add_argument("--input", default=None,
                    help="题库 JSON；不传时自动从 <pred-dir>/运行元信息.json 读取 input，"
                         "再按预测题号匹配 data/疑难评测pilot_*题.json（1000 题不会默认只评 200 题）")
    ap.add_argument("--pred-dir", default=str(BENCH_OUT_DIR), help="推理输出目录，默认 out/基准200")
    ap.add_argument("--systems", default="all", help="all 或逗号分隔的系统 id")
    ap.add_argument("--out", default=None, help="报告 JSON 路径，默认 <pred-dir>/评测报告.json")
    ap.add_argument("--markdown", default=None, help="报告 Markdown 路径，默认 <pred-dir>/评测报告.md")
    ap.add_argument("--judge", choices=["llm"], default="llm", help="答案裁判方式（仅 llm；Unsloth 关闭 Reasoning）")
    ap.add_argument("--judge-provider", choices=["auto", "local", "remote", "dual"],
                    default=None,
                    help="Judge 端点：auto/local/remote/dual（dual=本地+远程双端点池，按 local_llm_workers/remote_llm_workers 限并发）")
    ap.add_argument("--judge-workers", type=int, default=4, help="LLM Judge 并发数，默认 4")
    ap.add_argument("--limit", type=int, default=None, help="只评测前 N 题（冒烟测试）")
    ap.add_argument("--ids", default=None, help="只评测指定题号")
    ap.add_argument("--no-cache", action="store_true", help="禁用 Judge 磁盘缓存")
    ap.add_argument("--no-reuse", action="store_true",
                    help="禁用已有评测报告复用，强制所有系统重新调用 Judge")
    args = ap.parse_args(argv)

    pred_dir = Path(args.pred_dir).resolve()
    out_json = Path(args.out).resolve() if args.out else pred_dir / "评测报告.json"
    out_md = Path(args.markdown).resolve() if args.markdown else pred_dir / "评测报告.md"
    input_path, input_source = _resolve_input_path(pred_dir, args.input)
    print(f"[题库] 使用 {input_path}（来源：{input_source}）", flush=True)
    raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    qmeta = raw_data.get("meta") if isinstance(raw_data, dict) else {}
    questions = load_questions(input_path, limit=args.limit, ids=args.ids)
    if not questions:
        print(json.dumps({"error": "没有可评测的题目"}, ensure_ascii=False))
        return 1
    wanted = parse_system_list(args.systems)

    judge = UnslothJudge(
        provider=getattr(args, "judge_provider", None),
        use_cache=not args.no_cache,
    )
    judge_t0 = time.time()
    systems_metrics: dict[str, dict] = {}
    system_rows: dict[str, list[dict]] = {}
    missing: list[str] = []
    prediction_sources: dict[str, str] = {}
    reused_systems: dict[str, dict] = {}
    report_cache: dict[Path, dict | None] = {}
    for sid in wanted:
        primary_path = pred_dir / f"推理_{sid}.jsonl"
        pred_path, pred_source = _resolve_prediction_path(sid, pred_dir, questions)
        if pred_path is None:
            print(f"[跳过] 缺少预测文件：{primary_path}", flush=True)
            missing.append(sid)
            continue
        if pred_source == "fallback":
            print(f"[回退] {pred_dir} 中缺少 {sid}，自动使用 {pred_path}", flush=True)
        predictions = read_jsonl_last(pred_path)
        prediction_sources[sid] = str(pred_path)
        label = SYSTEMS[sid]["label"]
        if not args.no_reuse:
            reused_rows, reused_from = _find_reusable_system_rows(
                sid, pred_dir, questions, predictions, report_cache
            )
            if reused_rows is not None and reused_from is not None:
                rows = reused_rows
                m = compute_metrics(rows)
                systems_metrics[sid] = m
                system_rows[sid] = rows
                reused_systems[sid] = {"report": str(reused_from), "n": len(rows)}
                print(
                    f"[复用] {sid} 已有完整评分 {len(rows)} 题，来源 {reused_from}，跳过 Judge",
                    flush=True,
                )
                print(
                    f"[{sid}] n={m.get('n')} AnswerErr={m.get('answer_error_rate'):.3f} "
                    f"ExecErr={m.get('executable_error_rate'):.3f} "
                    f"SafeExit={m.get('safe_exit_rate')} Audit={m.get('audit_trail_completeness'):.3f}",
                    flush=True,
                )
                continue
        print(f"\n=== LLM Judge: {label}（{sid}） 预测 {len(predictions)} 题 / 评测 {len(questions)} 题 ===", flush=True)
        if len(predictions) != len(questions) and not args.limit and not args.ids:
            print(
                f"[提示] 预测 {len(predictions)} 题 与评测 {len(questions)} 题不一致；"
                f"如果预测是 1000 题，请确认 --input 或运行元信息.json 指向 1000 题库。",
                flush=True,
            )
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

    pred_meta = _read_run_meta(pred_dir)
    _merge_fallback_meta(pred_meta, prediction_sources, pred_dir)
    pred_meta["input"] = str(input_path)
    pred_meta["prediction_sources"] = prediction_sources
    if reused_systems:
        pred_meta["reused_systems"] = reused_systems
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
