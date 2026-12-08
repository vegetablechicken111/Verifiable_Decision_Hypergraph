# -*- coding: utf-8 -*-
"""产物备份：把每次实验迭代的产物归档到 ``产物备份/`` 下，方便横向对比。

为什么需要它
------------
这个项目每次跑完 ``extract / build / verify / export`` 都会覆盖 ``data/*.json``
和 ``out/``。如果直接改代码再重跑，上一轮的结果就没了，没法回答
“改动之后 I1 是涨了还是跌了”。所以每次迭代前先用这个脚本留一份快照。

它比手工复制聪明的地方
----------------------
1. 自动识别“哪些文件算产物”，不用你记路径；
2. 自动从产物里抽出关键指标（超边数、覆盖率、I1/I3/I4 等）写进 ``manifest.json``；
3. 给每个文件记录大小和 SHA1，指标相同但内容不同也能看出来；
4. ``--diff`` 直接对比两次备份的指标，自动标出涨跌；
5. 默认是“复制”，不动现场（复制完还能继续 build/verify）；
   要真正清空现场才用 ``--move``，而且会二次确认。

常用命令
--------
    python 产物备份.py                          # 自动命名，复制当前全部产物
    python 产物备份.py --label baseline         # 带上自定义标签
    python 产物备份.py --list                   # 查看已有备份
    python 产物备份.py --diff baseline latest   # 对比两次备份的指标
    python 产物备份.py --move --label old       # 归档后清空当前产物（会二次确认）
    python 产物备份.py --with-checkpoints       # 连批次断点一起备份
    python 产物备份.py --with-cache             # 连大模型缓存一起备份（可能很大）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKUP_ROOT = ROOT / "产物备份"

# 需要归档的单个文件，路径相对项目根目录。
# 只列出“实验结论型”产物；cache 和 __pycache__ 之类不在这里。
ARTIFACT_FILES = [
    "data/recommendations.json",
    "data/hyperedges.json",
    # 两路抽取（JSON 块级局部 + Markdown 章节全局）的产物
    "data/hyperedges_deep.json",
    "data/local_units.json",
    "data/global_units.json",
    "data/hypergraph.json",
    # 全局上下文补全和跨块融合的中间产物，对比实验时也要一起留档。
    "data/context_index.json",
    "data/global_links.json",
]

# 需要整目录归档的产物。
ARTIFACT_DIRS = [
    "out",
]

# 可选目录：默认不备份，用命令行开关打开。
OPTIONAL_DIRS = {
    "checkpoints": "data/checkpoints",
    "cache": "data/cache",
}


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _read_json(path: Path):
    """读 JSON；文件不存在或损坏时返回 None，不让备份流程崩掉。"""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] 读不了 {path.name}: {exc}")
        return None


def _sha1(path: Path, chunk: int = 1 << 20) -> str:
    """分块算 SHA1，避免把几百 MB 的文件一次读进内存。"""
    h = hashlib.sha1()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _human(size: int) -> str:
    """把字节数变成人看得懂的写法。"""
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f}{unit}" if unit != "B" else f"{size}B"
        size /= 1024
    return f"{size:.1f}GB"


def _git_info() -> dict:
    """记录当前 git 提交，方便知道这份产物是在哪个代码版本上跑出来的。"""
    def run(*args: str) -> str:
        try:
            out = subprocess.run(
                ["git", *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=5,
                encoding="utf-8",
                errors="replace",
            )
            return out.stdout.strip()
        except Exception:  # noqa: BLE001
            return ""

    commit = run("rev-parse", "--short", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    dirty = bool(run("status", "--porcelain"))
    return {"commit": commit, "branch": branch, "dirty": dirty}


# --------------------------------------------------------------------------- #
# 指标提取：备份时顺手把实验结论抓出来，后面 diff 才有东西比
# --------------------------------------------------------------------------- #
def collect_metrics() -> dict:
    """从当前产物里抽取一组可对比的关键指标。

    取不到的项目就给 ``None``，这样 ``--diff`` 能明确显示“这次没有这项”，
    而不是悄悄当成 0。
    """
    m: dict = {}

    # 推荐条数
    recs = _read_json(ROOT / "data/recommendations.json")
    if isinstance(recs, dict):
        m["recommendations"] = recs.get("count")
    elif isinstance(recs, list):
        m["recommendations"] = len(recs)
    else:
        m["recommendations"] = None

    # 抽取阶段的超边数与错误数
    edges = _read_json(ROOT / "data/hyperedges.json")
    if isinstance(edges, dict):
        summary = edges.get("summary") or {}
        m["hyperedges_extracted"] = edges.get("hyperedge_count")
        m["extract_errors"] = summary.get("error_count")
        m["extract_seconds"] = summary.get("seconds")
        m["extract_batches"] = summary.get("batches")
    else:
        m["hyperedges_extracted"] = None
        m["extract_errors"] = None
        m["extract_seconds"] = None
        m["extract_batches"] = None

    # 最终图的规模与组成
    graph = _read_json(ROOT / "data/hypergraph.json")
    meta = (graph or {}).get("meta") if isinstance(graph, dict) else None
    if isinstance(meta, dict):
        m["total_hyperedges"] = meta.get("total")
        # 两路抽取规模：local 来自 JSON 块级文本，global 来自 Markdown 章节
        m["local_edges"] = meta.get("local_edges")
        m["global_edges"] = meta.get("global_edges")
        m["fallback"] = meta.get("fallback")
        m["interface"] = meta.get("interface")
        m["safe_exits"] = meta.get("safe_exits_generated")
        m["variables"] = meta.get("variables")
        m["dependency_arcs"] = meta.get("dependency_arcs")
        m["duplicates_removed"] = meta.get("duplicates_removed")
        m["quote_repaired"] = (meta.get("quote_repair") or {}).get("repaired")
        scc = meta.get("scc") or {}
        m["scc_giant"] = scc.get("giant_size")
        m["scc_non_trivial"] = scc.get("non_trivial")
        m["scc_in_cycle"] = scc.get("in_cycle")
        m["negation_free_in_giant"] = scc.get("negation_free_in_giant")
    else:
        for key in (
            "total_hyperedges", "fallback", "interface", "safe_exits", "variables",
            "dependency_arcs", "duplicates_removed", "quote_repaired",
            "scc_giant", "scc_non_trivial", "scc_in_cycle", "negation_free_in_giant",
        ):
            m[key] = None

    # 四条不变量与覆盖率
    inv = _read_json(ROOT / "out/invariants.json")
    inv = inv if isinstance(inv, dict) else {}
    m["I1_closure_rate"] = (inv.get("I1_evidence_closure") or {}).get("closure_rate")
    m["I2_legality_rate"] = (inv.get("I2_context_legality") or {}).get("legality_rate")
    m["I3_resolvability_rate"] = (inv.get("I3_conflict_resolvability") or {}).get("resolvability_rate")
    i4 = inv.get("I4_safe_exit") or {}
    m["I4_coverage_rate"] = i4.get("coverage_rate")
    m["I4_extracted_rate"] = i4.get("extracted_coverage_rate")
    m["necessity_rate"] = (inv.get("counterfactual_necessity") or {}).get("necessity_rate")
    cov = inv.get("coverage") or {}
    m["extraction_coverage_rate"] = cov.get("extraction_coverage_rate")
    m["fallback_rate"] = cov.get("fallback_rate")

    # 融合阶段（做了全局补全/跨块融合后才有）
    if isinstance(meta, dict):
        fusion = meta.get("fusion") or {}
        m["global_links"] = fusion.get("links_added")
        m["context_rules"] = fusion.get("context_rules")

    return m


# --------------------------------------------------------------------------- #
# 备份主流程
# --------------------------------------------------------------------------- #
def _existing_sources(with_checkpoints: bool, with_cache: bool) -> tuple[list[Path], list[Path], list[str]]:
    """返回 (存在的文件列表, 存在的目录列表, 缺失项说明)。"""
    files, dirs, missing = [], [], []

    for rel in ARTIFACT_FILES:
        p = ROOT / rel
        (files if p.exists() else missing).append(p if p.exists() else rel)

    for rel in ARTIFACT_DIRS:
        p = ROOT / rel
        if p.exists() and any(p.iterdir()):
            dirs.append(p)
        else:
            missing.append(rel)

    if with_checkpoints:
        p = ROOT / OPTIONAL_DIRS["checkpoints"]
        if p.exists():
            dirs.append(p)
        else:
            missing.append(OPTIONAL_DIRS["checkpoints"])

    if with_cache:
        p = ROOT / OPTIONAL_DIRS["cache"]
        if p.exists():
            dirs.append(p)
        else:
            missing.append(OPTIONAL_DIRS["cache"])

    return files, dirs, [str(x) for x in missing]


def _copy_or_move(src: Path, dst: Path, move: bool) -> int:
    """复制或移动一个文件/目录，返回它占用的字节数。"""
    if src.is_dir():
        size = sum(f.stat().st_size for f in src.rglob("*") if f.is_file())
        if move:
            shutil.move(str(src), str(dst))
        else:
            shutil.copytree(src, dst)
    else:
        size = src.stat().st_size
        if move:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    return size


def _make_name(label: str | None) -> str:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if label:
        safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in label)
        return f"{stamp}_{safe}"
    return stamp


def _write_manifest(target: Path, name: str, label: str | None, files: list[Path], dirs: list[Path]) -> dict:
    """在备份目录里写 manifest.json，记录时间、代码版本、指标和文件清单。"""
    entries = []
    for src in list(files) + list(dirs):
        base = src.relative_to(ROOT)
        if src.is_dir():
            for f in sorted(src.rglob("*")):
                if f.is_file():
                    entries.append({
                        "path": str(f.relative_to(ROOT)).replace("\\", "/"),
                        "bytes": f.stat().st_size,
                        "sha1": _sha1(f),
                    })
        else:
            entries.append({
                "path": str(base).replace("\\", "/"),
                "bytes": src.stat().st_size,
                "sha1": _sha1(src),
            })

    manifest = {
        "name": name,
        "label": label or "",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_root": str(ROOT),
        "git": _git_info(),
        "metrics": collect_metrics(),
        "file_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def do_backup(label: str | None, move: bool, with_checkpoints: bool, with_cache: bool) -> int:
    files, dirs, missing = _existing_sources(with_checkpoints, with_cache)

    if not files and not dirs:
        print("没有找到任何产物。先跑一下 parse / extract / build / verify 再来备份。")
        return 2

    name = _make_name(label)
    target = BACKUP_ROOT / name
    if target.exists():
        print(f"目标已存在，放弃：{target}")
        return 2

    if move:
        print("即将【移动】以下产物（当前目录会被清空）：")
        for p in list(files) + list(dirs):
            print(f"  - {p.relative_to(ROOT)}")
        answer = input("确认移动？输入 yes 继续：").strip().lower()
        if answer not in {"yes", "y"}:
            print("已取消。")
            return 1

    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)

    total = 0
    for src in list(files) + list(dirs):
        rel = src.relative_to(ROOT)
        dst = target / rel
        size = _copy_or_move(src, dst, move)
        total += size
        print(f"  {'移动' if move else '复制'} {rel}  ({_human(size)})")

    manifest = _write_manifest(target, name, label, files, dirs)

    print()
    print(f"备份完成：产物备份/{name}")
    print(f"  文件数 {manifest['file_count']}，合计 {_human(manifest['total_bytes'])}")
    if manifest["git"]["commit"]:
        dirty = "（有未提交改动）" if manifest["git"]["dirty"] else ""
        print(f"  代码版本 {manifest['git']['commit']} {manifest['git']['branch']} {dirty}")

    key = manifest["metrics"]
    shown = [
        ("推荐条数", "recommendations"),
        ("抽取超边", "hyperedges_extracted"),
        ("最终超边", "total_hyperedges"),
        ("fallback", "fallback"),
        ("I1 闭包", "I1_closure_rate"),
        ("I3 可消解", "I3_resolvability_rate"),
        ("I4 抽取覆盖", "I4_extracted_rate"),
        ("抽取覆盖", "extraction_coverage_rate"),
    ]
    print("  关键指标：")
    for label_cn, k in shown:
        v = key.get(k)
        if v is not None:
            print(f"    {label_cn:12s} {v}")

    if missing:
        print(f"  [提醒] 以下产物不存在，未备份：{', '.join(missing)}")
    return 0


# --------------------------------------------------------------------------- #
# 列出与对比
# --------------------------------------------------------------------------- #
def _load_manifests() -> dict[str, dict]:
    """读出所有备份的 manifest，键是备份目录名。"""
    out: dict[str, dict] = {}
    if not BACKUP_ROOT.exists():
        return out
    for d in sorted(BACKUP_ROOT.iterdir()):
        if not d.is_dir():
            continue
        m = _read_json(d / "manifest.json")
        if isinstance(m, dict):
            out[d.name] = m
    return out


def _resolve(name: str, manifests: dict[str, dict]) -> str | None:
    """支持用标签或 latest / oldest 来指代某次备份。"""
    if not manifests:
        return None
    names = list(manifests)
    if name in {"latest", "last", "newest"}:
        return names[-1]
    if name in {"oldest", "first"}:
        return names[0]
    if name in manifests:
        return name
    # 按标签匹配（可能是唯一前缀）
    hits = [n for n, m in manifests.items() if m.get("label") == name]
    if len(hits) == 1:
        return hits[0]
    # 按目录名前缀匹配
    hits = [n for n in names if n.startswith(name)]
    if len(hits) == 1:
        return hits[0]
    return None


def do_list() -> int:
    manifests = _load_manifests()
    if not manifests:
        print("还没有任何备份。跑一次 `python 产物备份.py` 试试。")
        return 0

    print(f"{'备份目录':38s} {'标签':14s} {'超边':>6s} {'I1':>7s} {'覆盖':>7s}")
    print("-" * 78)
    for name, m in manifests.items():
        met = m.get("metrics") or {}
        total = met.get("total_hyperedges")
        i1 = met.get("I1_closure_rate")
        cov = met.get("extraction_coverage_rate")
        print(
            f"{name:38s} {(m.get('label') or '-'):14s} "
            f"{(total if total is not None else '-'):>6} "
            f"{(f'{i1:.4f}' if isinstance(i1, (int, float)) else '-'):>7s} "
            f"{(f'{cov:.4f}' if isinstance(cov, (int, float)) else '-'):>7s}"
        )
    print()
    print("对比两次：python 产物备份.py --diff <A> <B>   （A/B 可以是目录名、标签、latest）")
    return 0


def do_diff(a: str, b: str) -> int:
    manifests = _load_manifests()
    if len(manifests) < 1:
        print("还没有任何备份可供对比。")
        return 2
    na, nb = _resolve(a, manifests), _resolve(b, manifests)
    if not na:
        print(f"找不到备份：{a}（用 --list 看已有备份）")
        return 2
    if not nb:
        print(f"找不到备份：{b}（用 --list 看已有备份）")
        return 2

    ma, mb = manifests[na], manifests[nb]
    met_a, met_b = ma.get("metrics") or {}, mb.get("metrics") or {}

    print(f"A = {na}  ({ma.get('created_at')})")
    print(f"B = {nb}  ({mb.get('created_at')})")
    print()
    print(f"{'指标':26s} {'A':>12s} {'B':>12s} {'变化':>12s}")
    print("-" * 68)

    keys = list(dict.fromkeys(list(met_a) + list(met_b)))
    for k in keys:
        va, vb = met_a.get(k), met_b.get(k)
        if va is None and vb is None:
            continue
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = vb - va
            if isinstance(delta, float):
                arrow = f"{delta:+.4f}"
            else:
                arrow = f"{delta:+d}"
            if delta == 0:
                arrow = "0"
            print(f"{k:26s} {va:>12} {vb:>12} {arrow:>12}")
        else:
            print(f"{k:26s} {str(va):>12s} {str(vb):>12s} {'-':>12s}")

    # 两个备份的目录名不同但指标完全相同，多半是重复归档，值得提醒。
    if met_a == met_b:
        print()
        print("[提醒] 两次备份的指标完全一致，可能是重复归档了同一轮结果。")
    return 0


# --------------------------------------------------------------------------- #
# 命令行入口
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass

    p = argparse.ArgumentParser(
        prog="产物备份",
        description="把一次实验迭代的产物归档到 产物备份/ 下，便于对比。",
    )
    p.add_argument("--label", default=None, help="给这次备份起个名字，如 baseline / fix-quote")
    p.add_argument("--move", action="store_true",
                   help="归档后清空当前产物（默认只复制，不动现场；会二次确认）")
    p.add_argument("--with-checkpoints", action="store_true", help="同时备份 data/checkpoints")
    p.add_argument("--with-cache", action="store_true", help="同时备份 data/cache（可能很大）")
    p.add_argument("--list", action="store_true", help="列出已有备份")
    p.add_argument("--diff", nargs=2, metavar=("A", "B"), help="对比两次备份的指标")
    args = p.parse_args(argv)

    if args.list:
        return do_list()
    if args.diff:
        return do_diff(args.diff[0], args.diff[1])
    return do_backup(args.label, args.move, args.with_checkpoints, args.with_cache)


if __name__ == "__main__":
    raise SystemExit(main())
