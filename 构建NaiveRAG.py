# -*- coding: utf-8 -*-
"""构建 Naive RAG 基线知识库：LangChain 切块 + BGE-M3 向量库。

链路：
    parsed_guidelines/*.md
      -> LangChain RecursiveCharacterTextSplitter（1200 tokens / overlap 100）
      -> SiliconFlow BAAI/bge-m3 embedding（.env）
      -> LangChain InMemoryVectorStore 落盘到 kg/naiverag/<book>/vector_store.json

答案生成阶段仍走远程讯飞 Spark X2.6（见 NaiveRAG适配.py），本脚本不调用 LLM。
重排在推理阶段由 BAAI/bge-reranker-v2-m3（.env siliconflow_model_name）完成。

用法：
    python 构建NaiveRAG.py --books all
    python 构建NaiveRAG.py --books htn --limit-chars 20000 --fresh   # 冒烟
"""
from __future__ import annotations

import argparse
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
from hgx.基准评测.NaiveRAG公共 import SiliconFlowBGE3Embeddings  # noqa: E402

BOOK_SPECS = {
    "htn": ("Hypertension", "*High_Blood_Pressure*"),
    "af": ("Atrial_Fibrillation", "*Atrial_Fibrillation*"),
    "hf": ("Heart_Failure", "*heart-failure*"),
    "cad1": ("Coronary_Artery_Disease", "*Chronic*"),
    "cad2": ("Coronary_Artery_Disease", "*Acute*"),
}
DEFAULT_BOOKS = ("af", "htn", "hf", "cad1", "cad2")
DEFAULT_OUT_DIR = config.ROOT / "kg" / "naiverag"


def find_guideline_md(folder: str, pattern: str) -> Path:
    base = config.PARSED_DIR / folder
    files = sorted(base.glob("MinerU_markdown_*.md")) if base.exists() else []
    matched = [p for p in files if fnmatch.fnmatch(p.name.lower(), pattern.lower())]
    if not matched:
        matched = files
    if not matched:
        raise FileNotFoundError(f"找不到指南 Markdown：{base}（pattern={pattern}）")
    return matched[0]


def build_one(book: str, args, embeddings: SiliconFlowBGE3Embeddings) -> dict:
    from langchain_core.documents import Document
    from langchain_core.vectorstores import InMemoryVectorStore
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    folder, pattern = BOOK_SPECS[book]
    md = find_guideline_md(folder, pattern)
    text = md.read_text(encoding="utf-8")
    if args.limit_chars:
        text = text[: int(args.limit_chars)]
    out_dir = Path(args.out_dir) / book
    if args.fresh and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="o200k_base",
        chunk_size=int(args.chunk_size),
        chunk_overlap=int(args.chunk_overlap),
        add_start_index=True,
    )
    t0 = time.time()
    docs = splitter.create_documents(
        [text],
        metadatas=[{"book": book, "source": md.name, "path": str(md)}],
    )
    ids = [f"{book}-{i:05d}" for i in range(len(docs))]
    for doc, cid in zip(docs, ids):
        doc.metadata["chunk_id"] = cid

    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(docs, ids=ids)
    store_path = out_dir / "vector_store.json"
    store.dump(str(store_path))
    elapsed = time.time() - t0

    summary = {
        "book": book,
        "input_md": str(md),
        "input_chars": len(text),
        "chunks": len(docs),
        "seconds": round(elapsed, 1),
        "chunk_size": int(args.chunk_size),
        "chunk_overlap": int(args.chunk_overlap),
        "embedding_model": embeddings.model,
        "embedding_dim": embeddings.dim,
        "embedding_tpm": int(args.embedding_tpm),
        "embedding_rpm": int(args.embedding_rpm),
        "embedding_stats": embeddings.stats(),
        "vector_store": str(store_path),
        "vector_store_bytes": store_path.stat().st_size if store_path.exists() else 0,
    }
    (out_dir / "构建摘要.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[NaiveRAG] 完成 {book}: {len(docs)} chunks，"
        f"{summary['seconds']}s，{store_path}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="构建 Naive RAG 向量库（LangChain + BGE-M3）")
    ap.add_argument("--books", default="all", help="all 或逗号分隔：af,htn,hf,cad1,cad2")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="输出根目录，默认 kg/naiverag")
    ap.add_argument("--chunk-size", type=int, default=1200, help="切块 token 数，默认 1200")
    ap.add_argument("--chunk-overlap", type=int, default=100, help="切块重叠 token，默认 100")
    ap.add_argument("--embedding-model", default=None, help="覆盖 .env 的 siliconflow_embedding_name")
    ap.add_argument("--embedding-dim", type=int, default=None, help="Embedding 维度，默认 env/1024")
    ap.add_argument("--embedding-batch-num", type=int, default=8, help="每次 embedding 文本数，默认 8")
    ap.add_argument("--embedding-tpm", type=int, default=420_000, help="本地 Embedding TPM 上限")
    ap.add_argument("--embedding-rpm", type=int, default=1_200, help="本地 Embedding RPM 上限")
    ap.add_argument("--limit-chars", type=int, default=0, help="只取每本前 N 字符（冒烟）")
    ap.add_argument("--fresh", action="store_true", help="构建前删除目标 book 目录")
    ap.add_argument("--no-cache", action="store_true", help="等价 --fresh（强制重建向量库）")
    args = ap.parse_args(argv)

    if args.no_cache:
        args.fresh = True
        print("[NaiveRAG] --no-cache 已生效：删除已有 book 向量库并重建", flush=True)
    raw = str(args.books or "all").strip().lower()
    if raw in {"all", "全部", "*"}:
        books = list(DEFAULT_BOOKS)
    else:
        books = [b.strip().lower() for b in raw.replace("，", ",").split(",") if b.strip()]
        unknown = [b for b in books if b not in BOOK_SPECS]
        if unknown:
            ap.error(f"未知 book：{unknown}；可选 {','.join(BOOK_SPECS)},all")
    args.out_dir = Path(args.out_dir).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    embeddings = SiliconFlowBGE3Embeddings(
        model=args.embedding_model,
        dim=args.embedding_dim,
        batch_size=args.embedding_batch_num,
        tpm=args.embedding_tpm,
        rpm=args.embedding_rpm,
    )
    print(
        f"[NaiveRAG] embedding={embeddings.model} ({embeddings.dim}维) "
        f"batch={args.embedding_batch_num} tpm<={args.embedding_tpm} "
        f"books={','.join(books)} out={args.out_dir}",
        flush=True,
    )
    summaries = []
    failed = []
    for book in books:
        try:
            summaries.append(build_one(book, args, embeddings))
        except Exception as exc:  # noqa: BLE001
            failed.append({"book": book, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[NaiveRAG] {book} 构建失败：{type(exc).__name__}: {exc}", flush=True)
    out = {
        "mode": "naiverag_langchain_bge_m3",
        "embedding_model": embeddings.model,
        "embedding_dim": embeddings.dim,
        "books": summaries,
        "failed": failed,
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out_dir / "构建汇总.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[NaiveRAG] 完成 {len(summaries)}/{len(books)} 本；输出 {args.out_dir}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
