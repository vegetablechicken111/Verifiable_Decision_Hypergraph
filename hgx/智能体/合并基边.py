# -*- coding: utf-8 -*-
"""离线合并：推荐级 base 边 + 已有章节树 deep 边，避免重跑一小时。

用法：
    python -m hgx.智能体.合并基边 \
      --deep out/智能体结果_全量_树.json \
      --out out/智能体结果_全量_树_merged.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .. import 指南解析, 配置, 表格抽取
from .工具执行 import load_edges
from .工具 import to_ir as _to_ir


def merge_with_base(deep_edges):
    """把章节树 deep 边自动并入推荐级 base 边，返回合并后的 IR 列表。"""
    recs = 指南解析.load(配置.RECOMMENDATIONS_JSON)
    texts = {str(r.id): (r.text or "") for r in recs}
    base_raw, _ = 表格抽取.load(配置.HYPEREDGES_JSON)
    by_rec = {}
    for raw in base_raw:
        ir = _to_ir(raw)
        if ir.source_id:
            by_rec.setdefault(ir.source_id, ir)
    unmatched = []
    for ir in deep_edges:
        quotes = [a.quote for a in ir.tail if len(a.quote) >= 12]
        best, score = "", 0
        for rid, text in texts.items():
            hit = sum(1 for q in quotes if q in text)
            if hit > score:
                best, score = rid, hit
        if best and best in by_rec:
            target = by_rec[best]
            seen = {(a.var, a.op, str(a.value)) for a in target.tail}
            for a in ir.tail:
                key = (a.var, a.op, str(a.value))
                if key not in seen:
                    target.tail.append(a)
                    seen.add(key)
        else:
            unmatched.append(ir)
    return list(by_rec.values()) + unmatched


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hgx.智能体.合并基边")
    ap.add_argument("--deep", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    deep_edges = load_edges(args.deep)
    out_edges = merge_with_base(deep_edges)
    payload = {"edges": [asdict(e) for e in out_edges], "errors": [],
               "merge_stats": {"deep": len(deep_edges), "out": len(out_edges)}}
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    print(payload["merge_stats"], "->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
