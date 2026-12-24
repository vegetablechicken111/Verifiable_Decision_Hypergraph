# -*- coding: utf-8 -*-
"""用讯飞 spark-x2.6 构建 HyperGraphRAG 超图（五本 AHA/ACC 指南）。

用法（在项目根目录 D:\\hypergraph专家系统 下运行）：

    python 构建HyperGraphRAG.py --books all
    python 构建HyperGraphRAG.py --books htn --limit-chars 20000   # 冒烟
    python 构建HyperGraphRAG.py --books all --fresh               # 删除旧工作区后重建
    python 构建HyperGraphRAG.py --books all --no-cache            # 禁用缓存 + 删除旧工作区，真正从头重跑

默认：
* LLM：讯飞 spark-x2.6（读取 .env 的 XUNFEI_LLM_API_URL / XUNFEI_LLM_API_KEY）；
* Embedding：.env 的 siliconflow_embedding_name（BAAI/bge-m3，1024 维）；
* 输出：kg/hypergraphrag/<book>/（book = af, htn, hf, cad1, cad2）；
* 切块：1200 tokens / 重叠 100（与 GraphRAG/LightRAG 基线一致）；
* 抽取轮数 gleaning：默认 0（与 LightRAG 基线一致，减少调用；官方默认 2，可用 --gleaning 覆盖）；
* 思考开关：默认关闭（reasoning-effort=none / budget=0）；spark-x2.6 开思考时会把 token
  全烧在 reasoning 上导致 content 为空，实测不可用；
* Embedding：默认 16 并发，但本地滑动窗口限流到 420000 TPM / 1200 RPM（官网 500000/2000，
  留安全余量），避免 429 退避导致 embedding 阶段空转。

HyperGraphRAG 原版没有 reranker，只有 embedding 向量检索，因此本脚本不额外加 reranker。
"""
from __future__ import annotations

import argparse
import asyncio
import fnmatch
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hgx import 配置 as config  # noqa: E402
from hgx.基准评测.模型 import XunfeiClient, XunfeiSettings  # noqa: E402
from hgx.基准评测.HyperGraphRAG接口 import (  # noqa: E402
    KG_HYPERGRAPHRAG,
    create_rag,
    ensure_importable,
    make_embed_func,
    resolve_repo_root,
)

# book -> (parsed_guidelines 子目录, 文件名通配符)
BOOK_SPECS = {
    "htn": ("Hypertension", "*High_Blood_Pressure*"),
    "af": ("Atrial_Fibrillation", "*Atrial_Fibrillation*"),
    "hf": ("Heart_Failure", "*heart-failure*"),
    "cad1": ("Coronary_Artery_Disease", "*Chronic*"),
    "cad2": ("Coronary_Artery_Disease", "*Acute*"),
}
DEFAULT_BOOKS = ("af", "htn", "hf", "cad1", "cad2")


def find_guideline_md(folder: str, pattern: str) -> Path:
    base = config.PARSED_DIR / folder
    files = sorted(base.glob("MinerU_markdown_*.md")) if base.exists() else []
    matched = [p for p in files if fnmatch.fnmatch(p.name.lower(), pattern.lower())]
    if not matched:
        matched = files
    if not matched:
        raise FileNotFoundError(f"找不到指南 Markdown：{base}（pattern={pattern}）")
    return matched[0]


def make_build_client(args) -> XunfeiClient:
    settings = XunfeiSettings.from_env()
    settings.model = str(args.model or "spark-x2.6").strip()
    settings.max_tokens = int(args.max_tokens)
    settings.reasoning_effort = str(args.reasoning_effort)
    settings.reasoning_budget = int(args.reasoning_budget)
    settings.timeout = float(args.timeout)
    settings.retries = int(args.retries)
    settings.max_concurrency = max(1, min(20, int(args.workers)))
    settings.use_cache = not bool(args.no_cache)
    settings.cache_dir = config.CACHE_DIR / "HyperGraphRAG"
    if not settings.api_url:
        raise RuntimeError("缺少 XUNFEI_LLM_API_URL，请检查 .env")
    if not settings.api_key:
        raise RuntimeError("缺少 XUNFEI_LLM_API_KEY，请检查 .env")
    return XunfeiClient(settings=settings, use_cache=settings.use_cache)


def graph_counts(rag) -> dict:
    graph = getattr(getattr(rag, "chunk_entity_relation_graph", None), "_graph", None)
    if graph is None:
        return {"hyperedge_nodes": 0, "entity_nodes": 0, "edges": 0, "chunks": 0}
    hyper = 0
    entities = 0
    for nid, attrs in graph.nodes(data=True):
        if str(attrs.get("role") or "") == "hyperedge" or str(nid).startswith("<hyperedge>"):
            hyper += 1
        else:
            entities += 1
    chunks = len(getattr(getattr(rag, "text_chunks", None), "_data", {}) or {})
    return {
        "nodes": int(graph.number_of_nodes()),
        "hyperedge_nodes": int(hyper),
        "entity_nodes": int(entities),
        "edges": int(graph.number_of_edges()),
        "chunks": int(chunks),
    }


def build_one(book: str, args, client: XunfeiClient, embed_bundle) -> dict:
    folder, pattern = BOOK_SPECS[book]
    md = find_guideline_md(folder, pattern)
    text = md.read_text(encoding="utf-8")
    if args.limit_chars:
        text = text[: int(args.limit_chars)]
    out_dir = Path(args.out_dir) / book
    if args.fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"\n[HyperGraphRAG] 开始构建 {book} <- {md.name} "
        f"(chars={len(text):,}, out={out_dir})",
        flush=True,
    )
    t0 = time.time()
    rag = create_rag(
        out_dir,
        client=client,
        workers=args.workers,
        max_tokens=args.max_tokens,
        chunk_token_size=args.chunk_size,
        chunk_overlap_token_size=args.chunk_overlap,
        gleaning=args.gleaning,
        embedding_batch_num=args.embedding_batch_num,
        embedding_func_max_async=args.embedding_async,
        embedding_tpm=args.embedding_tpm,
        embedding_rpm=args.embedding_rpm,
        addon_params={"language": "English"},
        repo_root=args.repo_root,
        embed_bundle=embed_bundle,
    )
    rag.insert([text])
    elapsed = time.time() - t0
    counts = graph_counts(rag)
    summary = {
        "book": book,
        "input_md": str(md),
        "input_chars": len(text),
        "seconds": round(elapsed, 1),
        "repo_root": str(resolve_repo_root(args.repo_root)),
        "llm_model": client.settings.model,
        "reasoning_effort": args.reasoning_effort,
        "reasoning_budget": args.reasoning_budget,
        "embedding_model": rag._hgx_model_info["embedding_model"],
        "embedding_dim": rag._hgx_model_info["embedding_dim"],
        "embedding_batch_num": args.embedding_batch_num,
        "embedding_async": args.embedding_async,
        "embedding_tpm": args.embedding_tpm,
        "embedding_rpm": args.embedding_rpm,
        "embedding_limiter": (
            embed_bundle[0].limiter.stats()
            if hasattr(embed_bundle[0], "limiter") else None
        ),
        "chunk_token_size": args.chunk_size,
        "chunk_overlap_token_size": args.chunk_overlap,
        "gleaning": args.gleaning,
        "counts": counts,
        "xunfei_stats": client.describe_stats(),
    }
    (out_dir / "构建摘要.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[HyperGraphRAG] 完成 {book}：{counts}，耗时 {elapsed:.1f}s",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="用讯飞 spark-x2.6 构建 HyperGraphRAG 超图")
    ap.add_argument("--books", default="all", help="all 或逗号分隔：af,htn,hf,cad1,cad2")
    ap.add_argument("--out-dir", default=str(KG_HYPERGRAPHRAG), help="输出根目录，默认 kg/hypergraphrag")
    ap.add_argument("--model", default="spark-x2.6", help="讯飞建图模型，默认 spark-x2.6")
    ap.add_argument("--embedding-model", default=None,
                    help="覆盖 .env 的 siliconflow_embedding_name；默认读 .env（BAAI/bge-m3）")
    ap.add_argument("--embedding-dim", type=int, default=None, help="Embedding 维度，默认 1024")
    ap.add_argument("--embedding-batch-num", type=int, default=8, help="每次 embedding 请求的文本数，默认 8")
    ap.add_argument("--embedding-async", type=int, default=16,
                    help="Embedding 并发数，默认 16；实际发请求仍受本地 TPM/RPM 限流器约束")
    ap.add_argument("--embedding-tpm", type=int, default=420_000,
                    help="本地 Embedding TPM 上限，默认 420000（官网 500000，留安全余量）")
    ap.add_argument("--embedding-rpm", type=int, default=1_200,
                    help="本地 Embedding RPM 上限，默认 1200（官网 2000，留安全余量）")
    ap.add_argument("--workers", type=int, default=20,
                    help="讯飞 LLM 抽取并发数（1..20），默认 20（TPM 100 万、20 路上限）")
    ap.add_argument("--chunk-size", type=int, default=1200, help="切块 token 数，默认 1200")
    ap.add_argument("--chunk-overlap", type=int, default=100, help="切块重叠 token 数，默认 100")
    ap.add_argument("--gleaning", type=int, default=0,
                    help="每个 chunk 额外抽取轮数；默认 0（与 LightRAG 基线一致，节省调用），官方默认 2 可显式传入")
    ap.add_argument("--max-tokens", type=int, default=8192, help="单次生成 max_tokens，默认 8192")
    ap.add_argument("--reasoning-effort", default="none",
                    help="讯飞思考强度，默认 none（spark-x2.6 开思考会把 token 烧在 reasoning 上，content 为空）")
    ap.add_argument("--reasoning-budget", type=int, default=1000,
                    help="讯飞 reasoning budget，需与 reasoning-effort 配合")
    ap.add_argument("--timeout", type=float, default=600.0, help="单次 LLM 请求超时秒数，默认 600")
    ap.add_argument("--retries", type=int, default=4, help="LLM 请求重试次数，默认 4")
    ap.add_argument("--limit-chars", type=int, default=0, help="只取每本指南前 N 字符（冒烟用）")
    ap.add_argument("--fresh", action="store_true", help="构建前删除目标 book 工作区")
    ap.add_argument("--no-cache", action="store_true",
                    help="禁用 LLM 磁盘缓存并删除已有 book 工作区从头重建（等价 --fresh）")
    ap.add_argument("--repo-root", default=None, help="HyperGraphRAG 源码目录，默认 D:\\HyperGraphRAG")
    args = ap.parse_args(argv)

    if args.workers < 1 or args.workers > 20:
        ap.error("--workers 必须在 1..20 之间（讯飞平台并发上限 20）")
    if args.no_cache:
        # HyperGraphRAG 官方 insert() 会用工作区里的 kv_store_full_docs.json
        # 判断文档是否已处理；只关 XunfeiClient 缓存而不清工作区，会出现
        # “提示 All docs are already in the storage”并直接跳过抽取。
        args.fresh = True
        print(
            "[HyperGraphRAG] --no-cache 已生效：禁用 LLM 磁盘缓存，"
            "并删除已有 book 工作区从头重建（等价 --fresh）",
            flush=True,
        )
    raw_books = str(args.books or "all").strip().lower()
    if raw_books in {"all", "全部", "*"}:
        books = list(DEFAULT_BOOKS)
    else:
        books = [b.strip().lower() for b in raw_books.replace("，", ",").split(",") if b.strip()]
        unknown = [b for b in books if b not in BOOK_SPECS]
        if unknown:
            ap.error(f"未知 book：{unknown}；可选 {', '.join(BOOK_SPECS)}")
    args.out_dir = Path(args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ensure_importable(args.repo_root)
    client = make_build_client(args)
    embed_bundle = make_embed_func(
        model=args.embedding_model,
        dim=args.embedding_dim,
        batch_size=args.embedding_batch_num,
        tpm=args.embedding_tpm,
        rpm=args.embedding_rpm,
    )
    limiter_stats = getattr(embed_bundle[0], "limiter", None)
    print(
        f"[HyperGraphRAG] LLM={client.settings.model} "
        f"effort={args.reasoning_effort}/{args.reasoning_budget} "
        f"embedding={embed_bundle[1]} ({embed_bundle[2]}维) "
        f"batch={args.embedding_batch_num} async={args.embedding_async} "
        f"tpm<={args.embedding_tpm} rpm<={args.embedding_rpm} "
        f"books={','.join(books)} out={args.out_dir}",
        flush=True,
    )
    if limiter_stats is not None and hasattr(limiter_stats, "stats"):
        print(f"[HyperGraphRAG] 限流器初始状态：{limiter_stats.stats()}", flush=True)
    summaries = []
    failed = []
    for book in books:
        try:
            summaries.append(build_one(book, args, client, embed_bundle))
        except Exception as exc:  # noqa: BLE001
            failed.append({"book": book, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[HyperGraphRAG] {book} 构建失败：{type(exc).__name__}: {exc}", flush=True)
    all_summary = {
        "model": client.settings.model,
        "embedding_model": embed_bundle[1],
        "embedding_dim": embed_bundle[2],
        "books": summaries,
        "failed": failed,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out_dir / "构建汇总.json").write_text(
        json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[HyperGraphRAG] 完成 {len(summaries)}/{len(books)} 本；输出 {args.out_dir}", flush=True)
    if failed:
        for item in failed:
            print(f"  失败 {item['book']}: {item['error']}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
