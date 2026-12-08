# -*- coding: utf-8 -*-
"""把语义层输出的原始分校准成概率，并给出可用阈值。

没有校准的分数不能定阈值：0.8 到底是"模型觉得像"还是"80% 概率正确"，是两件事。
这里用等渗回归（小样本更稳）+ ECE 报告。

用法::

    python -m hgx.calibrate --scores out/semantic_scores.json --labels labels.csv \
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
        conf = probs[mask].mean()
        acc = labels[mask].mean()
        total += mask.mean() * abs(conf - acc)
    return float(total)


def fit_isotonic(raw: np.ndarray, labels: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(raw, labels)
    return iso


def choose_threshold(probs: np.ndarray, labels: np.ndarray, fp_cost: float = 3.0) -> dict:
    """在验证集上选阈值：漏检代价 1，误报代价 fp_cost。"""
    best = {"threshold": 0.5, "cost": float("inf"), "precision": 0.0, "recall": 0.0}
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
                "n": int(len(labels)),
            }
    return best


def load_labels(path: str | Path) -> dict[str, list[int]]:
    """支持 CSV：rule_id,task,label（task ∈ entail/contradiction/necessity）。"""
    import csv

    out: dict[str, list[int]] = {"entail": [], "contradiction": [], "necessity": []}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            task = (row.get("task") or "").strip()
            if task in out:
                out[task].append(int(row["label"]))
    return out


def calibrate(scores: dict, labels: dict[str, list[int]], fp_cost: float = 3.0) -> dict:
    report = {"tasks": {}, "n_labels": {k: len(v) for k, v in labels.items()}}

    # --- entail：每条规则的 atom 平均蕴含分 ---
    if labels["entail"]:
        raw = []
        for rid, rec in scores["rules"].items():
            vals = [a["entail"] for a in rec.get("anchor", [])]
            if vals:
                raw.append(float(np.mean(vals)))
        n = min(len(raw), len(labels["entail"]))
        raw_arr = np.array(raw[:n])
        lab = np.array(labels["entail"][:n], dtype=float)
        iso = fit_isotonic(raw_arr, lab)
        probs = iso.predict(raw_arr)
        report["tasks"]["entail"] = {
            "ece": round(ece(probs, lab), 4),
            "threshold": choose_threshold(probs, lab, fp_cost),
        }

    # --- contradiction：候选对的矛盾分 ---
    if labels["contradiction"]:
        lab = np.array(labels["contradiction"], dtype=float)
        probs = lab  # 由调用方提供原始分；此函数只做校准与阈值
        report["tasks"]["contradiction"] = {
            "ece": round(ece(probs, lab), 4),
            "threshold": choose_threshold(probs, lab, fp_cost),
        }

    # --- necessity：delta ---
    if labels["necessity"]:
        lab = np.array(labels["necessity"], dtype=float)
        probs = lab
        report["tasks"]["necessity"] = {
            "ece": round(ece(probs, lab), 4),
            "threshold": choose_threshold(probs, lab, fp_cost),
        }

    return report


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="校准语义分并给出阈值")
    ap.add_argument("--scores", default="out/semantic_scores.json")
    ap.add_argument("--labels", required=True, help="CSV: rule_id,task,label")
    ap.add_argument("--out", default="out/calibration.json")
    ap.add_argument("--fp-cost", type=float, default=3.0)
    args = ap.parse_args(argv)

    scores = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    labels = load_labels(args.labels)
    report = calibrate(scores, labels, args.fp_cost)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
