# -*- coding: utf-8 -*-
"""把语义层输出的原始分校准成概率，并给出可用阈值。

没有校准的分数不能定阈值：0.8 到底是"模型觉得像"还是"80% 概率正确"，是两件事。
这里用等渗回归（小样本更稳）+ 5 折 out-of-fold 的 ECE。

输入是标注文件（item 级）而不是规则级，因为一个规则有多个原子，规则级平均会把
"有一个原子不支持"的规则平均成"看起来支持"。

用法::

    python -m hgx.calibrate --labels ../work/labeling --scores out/semantic_scores.json \\
        --out out/calibration.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Expected Calibration Error。"""
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs < hi if i < bins - 1 else probs <= hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(probs[mask].mean() - labels[mask].mean())
    return float(total)


def fit_isotonic(raw: np.ndarray, labels: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    return IsotonicRegression(out_of_bounds="clip").fit(raw, labels)


def out_of_fold(raw: np.ndarray, labels: np.ndarray, folds: int = 5, seed: int = 0):
    """5 折 out-of-fold 预测，避免"同一批数据上拟合又评估"的假象。"""
    from sklearn.model_selection import KFold

    oof = np.zeros_like(raw, dtype=float)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(raw):
        iso = fit_isotonic(raw[tr], labels[tr])
        oof[te] = iso.predict(raw[te])
    return oof


def choose_threshold(probs: np.ndarray, labels: np.ndarray, fp_cost: float = 3.0) -> dict:
    """在验证集上选阈值：漏检代价 1，误报代价 fp_cost。"""
    best = {"threshold": 0.5, "cost": float("inf")}
    for t in np.linspace(0.05, 0.95, 91):
        pred = probs >= t
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        cost = fp * fp_cost + fn
        if cost < best["cost"]:
            best = {
                "threshold": round(float(t), 3),
                "cost": float(cost),
                "precision": round(tp / max(1, tp + fp), 4),
                "recall": round(tp / max(1, tp + fn), 4),
                "flagged": int(pred.sum()),
                "n": int(len(labels)),
            }
    return best


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def calibrate_all(labels_dir: Path, scores_path: Path, fp_cost: float = 3.0) -> dict:
    scores = json.loads(Path(scores_path).read_text(encoding="utf-8"))["rules"]
    report: dict = {"labels_dir": str(labels_dir), "scores": str(scores_path), "tasks": {}}

    # ---- entail：item 级（rule + atom）----
    items = _load_jsonl(labels_dir / "labels_entail.jsonl")
    raw, y, used = [], [], 0
    for it in items:
        rec = scores.get(it["rule"])
        if not rec:
            continue
        atom = next((a for a in rec.get("anchor", []) if a.get("var") == it["atom"]), None)
        if not atom:
            continue
        raw.append(float(atom["entail"]))
        y.append(1 if it["label"] == 2 else 0)
        used += 1
    if used >= 20:
        raw_a, y_a = np.array(raw), np.array(y)
        oof = out_of_fold(raw_a, y_a)
        iso = fit_isotonic(raw_a, y_a)
        thr_raw = choose_threshold(raw_a, y_a, fp_cost)
        thr_cal = choose_threshold(oof, y_a, fp_cost)
        thr_bal = choose_threshold(raw_a, y_a, 1.0)   # 漏检与误报同代价
        thr_safe = choose_threshold(raw_a, y_a, 3.0)  # 误报更贵，阈值更高
        report["tasks"]["entail"] = {
            "n": used,
            "positives": int(y_a.sum()),
            "ece_raw": round(ece(raw_a, y_a), 4),
            "ece_isotonic_oof": round(ece(oof, y_a), 4),
            "threshold_on_raw": thr_raw,
            "threshold_on_raw_balanced": thr_bal,
            "threshold_on_raw_safety": thr_safe,
            "threshold_on_calibrated": thr_cal,
            "isotonic_knots": [
                [round(float(x), 4), round(float(y_), 4)]
                for x, y_ in zip(iso.X_thresholds_, iso.y_thresholds_)
            ],
        }

    # ---- necessity：item 级（rule + atom，delta）----
    items = _load_jsonl(labels_dir / "labels_necessity.jsonl")
    raw, y, used = [], [], 0
    for it in items:
        rec = scores.get(it["rule"])
        if not rec:
            continue
        nec = rec.get("necessity", {}).get(it["atom"])
        if not nec:
            continue
        raw.append(float(nec["delta"]))
        y.append(int(it["label"]))
        used += 1
    if used >= 20:
        raw_a, y_a = np.array(raw), np.array(y)
        thr = choose_threshold(raw_a, y_a, fp_cost)
        report["tasks"]["necessity"] = {
            "n": used,
            "positives": int(y_a.sum()),
            "auc_note": "样本严重不平衡（正例占绝大多数），阈值只作参考",
            "threshold_on_delta": thr,
        }

    # ---- contradiction：本次标注里没有正例，无法校准 ----
    items = _load_jsonl(labels_dir / "labels_contradiction.jsonl")
    if items:
        pos = sum(1 for it in items if it.get("label") == 1)
        report["tasks"]["contradiction"] = {
            "n": len(items),
            "positives": pos,
            "calibratable": pos > 0,
            "note": "抽样中无真冲突，无法校准；冲突判定已改为决策对象口径，不使用 NLI 矛盾分",
        }

    return report


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="校准语义分并给出阈值")
    ap.add_argument("--labels", default="../work/labeling")
    ap.add_argument("--scores", default="out/semantic_scores.json")
    ap.add_argument("--out", default="out/calibration.json")
    ap.add_argument("--fp-cost", type=float, default=3.0)
    args = ap.parse_args(argv)

    report = calibrate_all(Path(args.labels), Path(args.scores), args.fp_cost)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:1200])
    return 0


if __name__ == "__main__":
    sys.exit(main())
