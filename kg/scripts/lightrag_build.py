"""Build a LightRAG knowledge graph over MinerU markdown with the NVIDIA endpoint.

Usage:
    python lightrag_build.py <md_path> --out <dir> [--limit-chars N] [--chunk 1200]

Writes <out>/summary.json with wall time, chunk count, entity/relation counts.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import requests
from lightrag import LightRAG
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc

BASE = os.environ.get("LR_BASE", "https://integrate.api.nvidia.com/v1")
KEY = (os.environ.get("LR_KEY") or os.environ.get("NV_KEY", "")).strip()
EMBED_BASE = os.environ.get("LR_EMBED_BASE", BASE)
EMBED_KEY = (os.environ.get("LR_EMBED_KEY") or os.environ.get("SF_KEY") or KEY).strip()
CHAT_MODEL = os.environ.get("LR_CHAT", "nvidia/nemotron-3.5-lightning-30b-a3b")
EMBED_MODEL = os.environ.get("LR_EMBED", "nvidia/nemotron-3.5-embed-8b")
EMBED_DIM = int(os.environ.get("LR_EMBED_DIM", "4096"))
SEND_INPUT_TYPE = os.environ.get(
    "LR_INPUT_TYPE", "0" if "bge" in os.environ.get("LR_EMBED", "").lower() else "1"
) == "1"
SEND_REASONING = os.environ.get("LR_REASONING", "1") == "1"
MAX_TOKENS = int(os.environ.get("LR_MAX_TOKENS", "4096"))


def _post(path, payload, timeout=300, retries=20, base=None, key=None):
    base = base or BASE
    key = (key or KEY).strip()
    last = None
    for attempt in range(retries):
        try:
            r = requests.post(
                base + path,
                json=payload,
                headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                timeout=timeout,
            )
            if r.status_code == 429:
                # 限流按秒级窗口，多试几次、每次短等，比长退避有效。
                time.sleep(min(12, 1 + attempt * 0.5) + random.uniform(0, 1))
                last = "429"
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"request failed: {last}")


def _embed_body(texts):
    body = {"model": EMBED_MODEL, "input": texts}
    if SEND_INPUT_TYPE:
        body["input_type"] = "passage"
    return body


async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for m in history_messages or []:
        messages.append(m)
    messages.append({"role": "user", "content": prompt})
    body = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
    }
    if SEND_REASONING:
        body["reasoning_effort"] = "none"
    data = await asyncio.to_thread(_post, "/chat/completions", body, 600)
    return data["choices"][0]["message"]["content"] or ""


async def embed_func(texts: list[str], **kwargs) -> np.ndarray:
    """NVIDIA embed with adaptive batching.

    The endpoint rejects oversized batches with 422, so on any failure the batch
    is halved and retried; a single item that still fails is truncated harder.
    """

    async def do_batch(chunk: list[str]) -> list[list[float]]:
        try:
            data = await asyncio.to_thread(
                _post, "/embeddings", _embed_body(chunk), 300, 3, EMBED_BASE, EMBED_KEY
            )
            return [d["embedding"] for d in data["data"]]
        except Exception:  # noqa: BLE001 - split and retry
            if len(chunk) == 1:
                # 422 多半是单条太长：逐步截短；空串也换成占位文本
                for limit in (2000, 800, 300):
                    shorter = [(chunk[0] or "unknown")[:limit]]
                    try:
                        data = await asyncio.to_thread(
                            _post, "/embeddings", _embed_body(shorter), 300, 3, EMBED_BASE, EMBED_KEY
                        )
                        return [d["embedding"] for d in data["data"]]
                    except Exception:
                        continue
                raise
            mid = max(1, len(chunk) // 2)
            return await do_batch(chunk[:mid]) + await do_batch(chunk[mid:])

    out: list[list[float]] = []
    batch = int(os.environ.get("LR_EMBED_BATCH", "4"))
    for i in range(0, len(texts), batch):
        chunk = [(t or "unknown")[:2000] for t in texts[i : i + batch]]
        out.extend(await do_batch(chunk))
    return np.array(out, dtype=np.float32)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("md")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-chars", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1200)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--guidance-file", default="", help="text file with entity type guidance")
    ap.add_argument("--gleaning", type=int, default=0, help="extra extraction rounds per chunk")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    text = Path(args.md).read_text(encoding="utf-8")
    if args.limit_chars:
        text = text[: args.limit_chars]
    print(f"input chars: {len(text):,}", flush=True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    rag = LightRAG(
        working_dir=args.out,
        llm_model_func=llm_func,
        llm_model_name=CHAT_MODEL,
        llm_model_max_async=args.concurrency,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBED_DIM, max_token_size=8000, func=embed_func, model_name=EMBED_MODEL
        ),
        chunk_token_size=args.chunk,
        chunk_overlap_token_size=100,
        entity_extract_max_gleaning=args.gleaning,
        default_llm_timeout=3600,       # proxy paces requests, so a single task can wait a long time
        default_embedding_timeout=3600,
        embedding_func_max_async=2,
        addon_params={"entity_types_guidance": open(args.guidance_file, encoding="utf-8").read()} if args.guidance_file else None,
    )
    t0 = time.time()
    init = getattr(rag, "initialize_storages", None)
    if init:
        r = init()
        if asyncio.iscoroutine(r):
            await r
    init_pipe = getattr(rag, "initialize_pipeline_status", None)
    if init_pipe:
        r = init_pipe()
        if asyncio.iscoroutine(r):
            await r

    await rag.ainsert(text)
    elapsed = time.time() - t0

    graph = rag.chunk_entity_relation_graph._graph
    summary = {
        "input_chars": len(text),
        "seconds": round(elapsed, 1),
        "entities": graph.number_of_nodes(),
        "relations": graph.number_of_edges(),
        "chunk_size": args.chunk,
        "model": CHAT_MODEL,
        "embed_model": EMBED_MODEL,
        "gleaning": 0,
    }
    Path(args.out, "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
