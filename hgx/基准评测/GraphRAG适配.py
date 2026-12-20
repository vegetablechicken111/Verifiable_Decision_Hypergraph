# -*- coding: utf-8 -*-
"""基准评测适配器：GraphRAG(local) 检索上下文 + 讯飞 spark 统一回答器。

注意：
* GraphRAG 离线索引已存在（KG.../graphrag/{af,hf,htn,cad1,cad2}）；
* 在线只调用其官方 LocalSearch context builder 取上下文（不调用 GraphRAG 自带生成），
  然后统一用讯飞 spark（low / budget 4000）按统一 JSON schema 回答；
* 与设计文档 §"各基线推理方式"保持一致：比较检索与生成能力，不冒充符号执行。
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from .. import 配置 as config
from .公共 import (
    KG_GRAPHRAG, error_row, make_row, normalize_unified, select_books, unified_rag_answer,
)
from .模型 import XunfeiClient

_ENV_LOCK = threading.RLock()


@contextmanager
def _临时环境(updates: dict[str, str]):
    with _ENV_LOCK:
        saved = {k: os.environ.get(k) for k in updates}
        try:
            for k, v in updates.items():
                if v is not None:
                    os.environ[k] = str(v)
            yield
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _sf_base() -> str:
    env = config.load_env()
    raw = str(env.get("siliconflow_api_base") or "https://api.siliconflow.cn/v1/rerank").strip()
    return raw.replace("/rerank", "").rstrip("/")


class GraphRAG适配器:
    system = "graphrag_local"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        max_context_chars: int = 24000,
        gg_root: Path | None = None,
        community_level: int = 2,
        answer_max_tokens: int = 8192,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_context_chars = int(max_context_chars)
        self.gg_root = Path(gg_root) if gg_root else KG_GRAPHRAG
        self.community_level = int(community_level)
        self.answer_max_tokens = int(answer_max_tokens)
        self._ws: dict[str, dict] = {}
        self._ws_global_lock = threading.RLock()
        self._row_lock = threading.Lock()

    def _env_for_graphrag(self) -> dict[str, str]:
        env = config.load_env()
        xf_url = str(env.get("XUNFEI_LLM_API_URL") or "")
        return {
            "GRAPHRAG_CHAT_MODEL": str(env.get("XUNFEI_LLM_MODEL") or ""),
            "GRAPHRAG_CHAT_BASE": xf_url.replace("/chat/completions", "").rstrip("/"),
            # 现有 settings.yaml 的 completion api_key 占位是 ${NVIDIA_API_KEY}
            # 这里临时指向讯飞 key，保证 GraphRAG 客户端初始化也使用讯飞配置
            "NVIDIA_API_KEY": str(env.get("XUNFEI_LLM_API_KEY") or ""),
            "SF_KEY": str(env.get("siliconflow_api_key") or ""),
            "GRAPHRAG_EMBED_BASE": _sf_base(),
            "GRAPHRAG_CALL_ARGS": "{temperature: 0, max_tokens: 8192, reasoning_effort: low, reasoning_budget: 4000}",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        }

    def _ensure_ws(self, book: str) -> dict:
        if book in self._ws:
            return self._ws[book]
        with self._ws_global_lock:
            if book in self._ws:
                return self._ws[book]
            root = self.gg_root / book
            if not (root / "settings.yaml").exists():
                raise FileNotFoundError(f"GraphRAG 工作区不存在：{root}")
            from graphrag.cli.query import _resolve_output_files
            from graphrag.config.embeddings import entity_description_embedding as ede
            from graphrag.config.load_config import load_config
            from graphrag.api.query import get_local_search_engine
            from graphrag.utils.api import get_embedding_store
            from graphrag.query.indexer_adapters import (
                read_indexer_entities, read_indexer_reports, read_indexer_relationships,
                read_indexer_text_units, read_indexer_covariates,
            )

            with _临时环境(self._env_for_graphrag()):
                cfg = load_config(root_dir=root)
                dfs = _resolve_output_files(
                    cfg,
                    output_list=["communities", "community_reports", "text_units", "relationships", "entities"],
                    optional_list=["covariates"],
                )
                entities = dfs["entities"]
                communities = dfs["communities"]
                reports = dfs["community_reports"]
                units = dfs["text_units"]
                rels = dfs["relationships"]
                cov = dfs.get("covariates")
                estore = get_embedding_store(config=cfg.vector_store, embedding_name=ede)
                engine = get_local_search_engine(
                    config=cfg,
                    reports=read_indexer_reports(reports, communities, self.community_level),
                    text_units=read_indexer_text_units(units),
                    entities=read_indexer_entities(entities, communities, self.community_level),
                    relationships=read_indexer_relationships(rels),
                    covariates={"claims": read_indexer_covariates(cov) if cov is not None else []},
                    response_type="Multiple Paragraphs",
                    description_embedding_store=estore,
                )
            ws = {"root": root, "cfg": cfg, "engine": engine, "lock": threading.Lock()}
            self._ws[book] = ws
            return ws

    def _context_for(self, q: dict, books: list[str]) -> tuple[str, list[str]]:
        query = f"{q.get('vignette') or ''}\n问题：{q.get('question') or ''}"
        parts: list[str] = []
        for book in books:
            ws = self._ensure_ws(book)
            cfg = ws["cfg"]
            ls = cfg.local_search
            max_ctx_tokens = int(getattr(ls, "max_context_tokens", 8000) or 8000)
            per_book_tokens = max(1800, min(max_ctx_tokens, 8000 // max(1, len(books))))
            with ws["lock"]:
                with _临时环境(self._env_for_graphrag()):
                    res = ws["engine"].context_builder.build_context(
                        query=query,
                        conversation_history=None,
                        text_unit_prop=ls.text_unit_prop,
                        community_prop=ls.community_prop,
                        conversation_history_max_turns=ls.conversation_history_max_turns,
                        conversation_history_user_turns_only=True,
                        top_k_mapped_entities=ls.top_k_entities,
                        top_k_relationships=ls.top_k_relationships,
                        include_entity_rank=True,
                        include_relationship_weight=True,
                        include_community_rank=False,
                        return_candidate_context=False,
                        max_context_tokens=per_book_tokens,
                    )
            chunks = res.context_chunks
            if isinstance(chunks, (list, tuple)):
                chunks = "\n".join(str(x) for x in chunks)
            text = str(chunks or "").strip()
            if text:
                parts.append(f"===== GraphRAG local 工作区 {book} =====\n{text}")
        return "\n\n".join(parts), books

    def _one(self, q: dict) -> dict:
        t0 = time.time()
        books = select_books(q)
        try:
            context, used_books = self._context_for(q, books)
            try:
                unified, raw = unified_rag_answer(
                    self.client,
                    question=str(q.get("question") or ""),
                    vignette=str(q.get("vignette") or ""),
                    context=context,
                    max_context_chars=self.max_context_chars,
                    max_tokens=self.answer_max_tokens,
                )
                extra = {
                    "books": used_books,
                    "context_chars": len(context),
                    "raw_content": raw[:2000],
                }
                return make_row(self.system, q, unified, elapsed=time.time() - t0, extra=extra)
            except Exception as exc:  # noqa: BLE001
                return make_row(
                    self.system, q,
                    {"answer": f"统一回答器失败：{exc}", "confidence": 0.0,
                     "executable": False, "safe_exit": True, "audit_trail": []},
                    elapsed=time.time() - t0,
                    extra={"books": used_books, "context_chars": len(context)},
                    error=f"answer_error:{type(exc).__name__}: {exc}"[:500],
                )
        except Exception as exc:  # noqa: BLE001
            return error_row(self.system, q, f"{type(exc).__name__}: {exc}", elapsed=time.time() - t0)

    def run(self, questions: list[dict]) -> list[dict]:
        if not questions:
            return []
        # 在进入线程池前预加载所有涉及工作区，避免多线程改写进程环境变量
        books: list[str] = []
        for q in questions:
            for b in select_books(q):
                if b not in books:
                    books.append(b)
        for b in books:
            try:
                self._ensure_ws(b)
            except Exception as exc:  # noqa: BLE001
                # 预加载失败时让单题错误记录，避免整个系统直接崩掉
                pass
        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(self.workers, len(questions))) as pool:
            futs = {pool.submit(self._one, q): q for q in questions}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001
                    row = error_row(self.system, futs[fut], f"{type(exc).__name__}: {exc}")
                with self._row_lock:
                    rows.append(row)
                if self.on_result:
                    self.on_result(row)
        return rows
