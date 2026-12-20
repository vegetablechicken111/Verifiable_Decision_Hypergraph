# -*- coding: utf-8 -*-
"""基准评测适配器：LightRAG(local) 检索上下文 + 讯飞 spark 统一回答器。

重要实现约束：
* LightRAG 同一进程的共享存储命名空间同一时刻只能有一个活动实例；
* 因此本适配器**按工作区顺序**加载一个 LightRAG 实例：先并发检索该工作区对应题目的
  context，完成后 finalize_storages 释放，再加载下一个工作区；
* 全部题目的上下文收集完成后，再用讯飞 spark 统一回答器（low / budget4000）批量生成
  unified JSON；这样既避免多实例共享存储冲突，也不会逐题重新加载索引；
* 工作区复用已有 ``KG_LightRAG_GraphRAG_完整包_2026-12-16/lightrag/kg2_*`` 和 BGE-M3 向量。
"""
from __future__ import annotations

import asyncio
import random
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import requests

from .. import 配置 as config
from .公共 import (
    KG_LIGHTRAG, error_row, make_row, select_books, unified_rag_answer,
)
from .模型 import XunfeiClient


def _sf_embed_settings() -> tuple[str, str, str, int]:
    env = config.load_env()
    raw_base = str(env.get("siliconflow_api_base") or "https://api.siliconflow.cn/v1/rerank").strip()
    base = raw_base.replace("/rerank", "").rstrip("/")
    key = str(env.get("siliconflow_api_key") or "").strip()
    return base, key, "BAAI/bge-m3", 1024


def _sf_rerank_settings() -> tuple[str, str, str]:
    """硅基流动 BGE Reranker：.env 的 siliconflow_api_base 就是 rerank 端点。"""
    env = config.load_env()
    endpoint = str(env.get("siliconflow_api_base") or "https://api.siliconflow.cn/v1/rerank").strip()
    key = str(env.get("siliconflow_api_key") or "").strip()
    model = str(env.get("siliconflow_model_name") or "BAAI/bge-reranker-v2-m3").strip()
    return endpoint, key, model


# LightRAG local 默认会调用一次 LLM 抽关键词；在讯飞 low/4000 下这一步单题约 30-50s，
# 且 200 题会产生 200 次额外调用。下面用本地临床术语映射生成 ll_keywords，
# 仍走 LightRAG 官方 local 检索 + BGE-M3 向量 + BGE Reranker，只跳过“抽关键词 LLM”。
_GUIDELINE_TERMS = {
    "AF": ["atrial fibrillation", "anticoagulation"],
    "HF": ["heart failure"],
    "HTN": ["hypertension", "blood pressure"],
    "CAD": ["coronary artery disease", "coronary heart disease"],
    "ACS": ["acute coronary syndrome", "myocardial infarction"],
}

_CLINICAL_ZH_EN = (
    ("心房颤动", "atrial fibrillation"), ("房颤", "atrial fibrillation"),
    ("预激", "preexcitation"), ("旁路", "accessory pathway"),
    ("心力衰竭", "heart failure"), ("心衰", "heart failure"), ("射血分数", "lvef"),
    ("高血压", "hypertension"), ("血压", "blood pressure"), ("降压", "blood pressure"),
    ("冠心病", "coronary artery disease"), ("冠脉", "coronary artery disease"),
    ("心肌梗死", "myocardial infarction"), ("心梗", "myocardial infarction"),
    ("急性冠脉综合征", "acute coronary syndrome"), ("心绞痛", "angina"),
    ("抗凝", "anticoagulation"), ("抗血小板", "antiplatelet"),
    ("华法林", "warfarin"), ("阿司匹林", "aspirin"), ("氯吡格雷", "clopidogrel"),
    ("替格瑞洛", "ticagrelor"), ("达比加群", "dabigatran"), ("利伐沙班", "rivaroxaban"),
    ("阿哌沙班", "apixaban"), ("肝素", "heparin"), ("低分子肝素", "low molecular weight heparin"),
    ("β阻滞剂", "beta blockers"), ("β受体阻滞剂", "beta blockers"),
    ("钙通道阻滞剂", "calcium channel blockers"), ("维拉帕米", "verapamil"),
    ("地尔硫䓬", "diltiazem"), ("地高辛", "digoxin"), ("胺碘酮", "amiodarone"),
    ("普罗帕酮", "propafenone"), ("伊布利特", "ibutilide"), ("普鲁卡因胺", "procainamide"),
    ("消融", "catheter ablation"), ("导管消融", "catheter ablation"),
    ("起搏", "pacing"), ("除颤器", "icd"), ("再同步化", "crt"),
    ("妊娠", "pregnancy"), ("怀孕", "pregnancy"), ("产后", "postpartum"),
    ("出血", "bleeding"), ("卒中", "stroke"), ("脑卒中", "stroke"),
    ("血栓", "thromboembolism"), ("栓塞", "embolism"), ("糖尿病", "diabetes"),
    ("肾功能", "renal function"), ("肾功能不全", "chronic kidney disease"),
    ("透析", "dialysis"), ("机械瓣", "mechanical valve"), ("二尖瓣", "mitral valve"),
    ("主动脉瓣", "aortic valve"), ("肺动脉", "pulmonary artery"),
    ("糖尿病", "diabetes"), ("哮喘", "asthma"), ("慢阻肺", "copd"),
    ("甲状腺", "thyroid"), ("低钾", "hypokalemia"), ("高钾", "hyperkalemia"),
    ("心率", "heart rate"), ("心室率", "ventricular rate"), ("节律控制", "rhythm control"),
    ("心率控制", "rate control"), ("心衰住院", "heart failure hospitalization"),
    ("利尿剂", "diuretic"), ("螺内酯", "spironolactone"), ("ARNI", "arni"),
    ("沙库巴曲", "sacubitril"), ("ACEI", "ace inhibitor"), ("ARB", "arb"),
    ("他汀", "statin"), ("降脂", "lipid lowering"), ("LDL", "ldl"),
    ("PCI", "pci"), ("支架", "stent"), ("搭桥", "cabg"), ("冠状动脉造影", "coronary angiography"),
    ("监测", "monitoring"), ("复查", "recheck"), ("剂量", "dose"),
    ("禁忌", "contraindicated"), ("不良反应", "adverse effect"), ("相互作用", "interaction"),
    ("妊娠期", "pregnancy"), ("哺乳", "breastfeeding"), ("高龄", "older adults"),
    ("房扑", "atrial flutter"), ("室上速", "supraventricular tachycardia"),
    ("室性心律失常", "ventricular arrhythmia"), ("心动过速", "tachycardia"),
    ("心动过缓", "bradycardia"), ("传导阻滞", "conduction block"),
    ("左室肥厚", "left ventricular hypertrophy"), ("蛋白尿", "albuminuria"),
    ("左室射血分数", "lvef"), ("CHA2DS2", "cha2ds2 vasc"),
)

_LOCAL_KEYWORD_STOP = {
    "the", "and", "with", "for", "that", "this", "from", "are", "is", "was", "were",
    "have", "has", "had", "not", "but", "or", "to", "of", "in", "on", "at", "by",
    "患者", "是否", "如何", "应该", "什么", "哪种", "下列", "关于", "以及", "需要",
    "如果", "可以", "请", "问题", "病历",
}


def _local_keywords(text: str, guidelines: list[str] | None = None, max_keywords: int = 14) -> list[str]:
    """不调用 LLM 的本地关键词：指南名 + 临床中英术语 + 原文英文实体 + 中文短片段。"""
    raw = str(text or "")
    low = raw.lower()
    out: list[str] = []

    def add(term: str) -> None:
        t = str(term or "").strip()
        if not t:
            return
        if t.lower() not in {x.lower() for x in out}:
            out.append(t)

    for g in guidelines or []:
        for term in _GUIDELINE_TERMS.get(str(g).strip().upper(), []):
            add(term)
    for zh, en in _CLINICAL_ZH_EN:
        if zh in raw or en.lower() in low:
            add(en)
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", raw):
        tl = tok.lower()
        if tl not in _LOCAL_KEYWORD_STOP and len(tl) >= 3:
            add(tl)
    if len(out) < 5:
        for seg in re.split(r"[，。；！？、：\s（）()\[\]【】,.;:!?/\\]+", raw):
            seg = seg.strip()
            if 2 <= len(seg) <= 16 and seg not in _LOCAL_KEYWORD_STOP:
                add(seg)
            if len(out) >= max_keywords:
                break
    if not out:
        add((raw[:80] or "clinical guideline"))
    return out[:max_keywords]


class _令牌窗口:
    """硅基流动 rerank 的本地 TPM 滑动窗口限流器（保守按字符数估算 token）。"""

    def __init__(self, limit: int, window: float = 60.0) -> None:
        self.limit = max(1, int(limit))
        self.window = max(1.0, float(window))
        self._events: deque[tuple[float, int, int]] = deque()
        self._cond = threading.Condition()
        self._seq = 0

    def _清理(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= self.window:
            self._events.popleft()

    def 获取(self, tokens: int) -> int:
        tokens = max(1, int(tokens))
        with self._cond:
            rid = self._seq
            self._seq += 1
            self._清理(time.time())
            while True:
                now = time.time()
                self._清理(now)
                used = sum(x[1] for x in self._events)
                if used + tokens <= self.limit:
                    self._events.append((now, tokens, rid))
                    return rid
                wait = self.window - (now - self._events[0][0]) + 0.05
                self._cond.wait(max(0.05, wait))

    def 结算(self, rid: int, actual_tokens: int) -> None:
        with self._cond:
            for i, e in enumerate(self._events):
                if e[2] == rid:
                    self._events[i] = (e[0], max(1, int(actual_tokens)), rid)
                    break
            self._cond.notify_all()


class LightRAG适配器:
    system = "lightrag_local"

    def __init__(
        self,
        *,
        workers: int = 4,
        client: XunfeiClient | None = None,
        on_result: Callable[[dict], None] | None = None,
        max_context_chars: int = 24000,
        lr_root: Path | None = None,
        llm_max_tokens: int = 8192,
        answer_max_tokens: int = 8192,
        rerank_enabled: bool = True,
        rerank_model: str | None = None,
        rerank_chunk_top_k: int = 20,
        rerank_min_score: float = 0.0,
        rerank_timeout: float = 45.0,
        keyword_mode: str = "local",
        rerank_candidates: int = 32,
        rerank_doc_chars: int = 1200,
        rerank_tpm: int = 420000,
        **_: dict,
    ) -> None:
        self.workers = max(1, int(workers))
        self.client = client or XunfeiClient()
        self.on_result = on_result
        self.max_context_chars = int(max_context_chars)
        self.lr_root = Path(lr_root) if lr_root else KG_LIGHTRAG
        self.llm_max_tokens = int(llm_max_tokens)
        self.answer_max_tokens = int(answer_max_tokens)
        self.rerank_enabled = bool(rerank_enabled)
        self.rerank_model = str(rerank_model or "").strip() or None
        self.rerank_chunk_top_k = max(1, int(rerank_chunk_top_k))
        self.rerank_min_score = max(0.0, float(rerank_min_score))
        self.rerank_timeout = max(5.0, float(rerank_timeout))
        self.keyword_mode = "llm" if str(keyword_mode).lower() == "llm" else "local"
        # BGE reranker 官网 L0：RPM=2000、TPM=500000；这里保守限到 420000，
        # 且只把 embedding 召回的前 N 个候选、每篇前 M 字符送入 rerank，避免单次请求几十万 token。
        self.rerank_candidates = max(self.rerank_chunk_top_k, min(128, int(rerank_candidates)))
        self.rerank_doc_chars = max(200, min(4000, int(rerank_doc_chars)))
        self.rerank_tpm = max(10000, int(rerank_tpm))
        self._rerank_tpm_window = _令牌窗口(self.rerank_tpm)
        self._row_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._rerank_stats = {
            "calls": 0, "failed": 0, "documents": 0, "seconds": 0.0,
            "tokens_estimated": 0, "throttle_waits": 0, "rate_limit_429": 0,
        }
        self._query_stats = {"queries": 0, "keyword_mode_local": 0, "keyword_mode_llm": 0}

    def _make_rag(self, book: str):
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        base, key, model, dim = _sf_embed_settings()
        if not key:
            raise RuntimeError("缺少 siliconflow_api_key，无法为 LightRAG 提供 BGE-M3 查询嵌入")
        client = self.client
        llm_max_tokens = self.llm_max_tokens
        embed_sem = threading.BoundedSemaphore(max(4, self.workers))

        def _embed_sync(texts: list[str]) -> Any:
            import numpy as np

            with embed_sem:
                r = requests.post(
                    base + "/embeddings",
                    json={"model": model, "input": [str(t)[:4000] for t in texts]},
                    headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                    timeout=180,
                )
                r.raise_for_status()
                data = r.json()
            items = sorted(data.get("data") or [], key=lambda d: int(d.get("index", 0)))
            return np.asarray([d["embedding"] for d in items], dtype="float32")

        async def embed_func(texts, **kwargs):
            return await asyncio.to_thread(_embed_sync, list(texts))

        async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            messages: list[dict] = []
            if system_prompt:
                messages.append({"role": "system", "content": str(system_prompt)})
            for m in history_messages or []:
                if isinstance(m, dict) and m.get("role") and m.get("content") is not None:
                    messages.append({"role": m["role"], "content": str(m["content"])})
            messages.append({"role": "user", "content": str(prompt or "")})
            return await asyncio.to_thread(client.chat, messages, max_tokens=llm_max_tokens)

        rerank_endpoint, rerank_key, rerank_model = _sf_rerank_settings()
        if self.rerank_model:
            rerank_model = self.rerank_model

        def _rerank_sync(query: str, documents: list[str], top_n: int | None = None) -> list[dict]:
            # 关键：LightRAG 一次会把全部召回 chunks 传给 rerank_model_func。
            # 原实现把 80~100 个 chunk、每个最长 4000 字符全部发给硅基流动，
            # 单请求可达数万 token；workers=4~8 并发时 TPM=500,000 很快被打满。
            docs = [str(d or "")[: self.rerank_doc_chars] for d in list(documents)[: self.rerank_candidates]]
            if not docs:
                return []
            n = max(1, min(int(top_n or len(docs)), len(docs)))
            q = str(query or "")[:1200]
            est_tokens = max(1, len(q) + sum(len(d) + 1 for d in docs))  # 中文按 1 字符≈1 token 保守估算
            body = {
                "model": rerank_model,
                "query": q,
                "documents": docs,
                "top_n": n,
            }
            t0 = time.time()
            tw = time.time()
            rid = self._rerank_tpm_window.获取(est_tokens)
            waited = time.time() - tw
            if waited > 1.0:
                with self._stats_lock:
                    self._rerank_stats["throttle_waits"] += 1
            results: list[dict] = []
            try:
                r = None
                for attempt in range(3):
                    try:
                        r = requests.post(
                            rerank_endpoint,
                            json=body,
                            headers={"Authorization": "Bearer " + rerank_key, "Content-Type": "application/json"},
                            timeout=self.rerank_timeout,
                        )
                        if r.status_code == 429:
                            with self._stats_lock:
                                self._rerank_stats["rate_limit_429"] += 1
                            if attempt < 2:
                                time.sleep((attempt + 1) * 2.0 + random.uniform(0.0, 1.0))
                                continue
                        r.raise_for_status()
                        break
                    except Exception as exc:  # noqa: BLE001
                        if attempt == 2:
                            raise exc
                        time.sleep((attempt + 1) * 1.5 + random.uniform(0.0, 0.8))
                if r is None:
                    raise RuntimeError("rerank 请求未发出")
                data = r.json()
                for item in data.get("results") or []:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index")
                    score = item.get("relevance_score")
                    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= len(docs):
                        continue
                    try:
                        score = float(score)
                    except Exception:  # noqa: BLE001
                        continue
                    results.append({"index": idx, "relevance_score": score})
                results.sort(key=lambda x: -x["relevance_score"])
                return results[:n]
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[LightRAG] Reranker 失败，退回原 chunks：{type(exc).__name__}: {exc} "
                    f"(docs={len(docs)}, est_tokens={est_tokens})",
                    file=sys.stderr, flush=True,
                )
                return []
            finally:
                self._rerank_tpm_window.结算(rid, est_tokens)
                with self._stats_lock:
                    self._rerank_stats["calls"] += 1
                    self._rerank_stats["documents"] += len(docs)
                    self._rerank_stats["seconds"] += round(time.time() - t0, 3)
                    self._rerank_stats["tokens_estimated"] += est_tokens

        async def rerank_func(query: str, documents: list[str], top_n: int | None = None, **kwargs):
            if not self.rerank_enabled:
                return []
            return await asyncio.to_thread(_rerank_sync, query, list(documents), top_n)

        return LightRAG(
            working_dir=str(self.lr_root / f"kg2_{book}"),
            llm_model_func=llm_func,
            llm_model_name=client.settings.model,
            embedding_func=EmbeddingFunc(
                embedding_dim=dim, max_token_size=8000, func=embed_func, model_name=model,
            ),
            rerank_model_func=rerank_func if self.rerank_enabled else None,
            rerank_model_max_async=max(4, self.workers),
            min_rerank_score=self.rerank_min_score,
            chunk_top_k=self.rerank_chunk_top_k,
        )

    async def _retrieve_book(
        self,
        book: str,
        pairs: list[tuple[str, str, list[str]]],
        on_context: Callable[[str, str], None] | None = None,
    ) -> dict[str, str]:
        """在一个 LightRAG 实例上并发查询某工作区；结束后释放存储。"""
        from lightrag import QueryParam

        rag = self._make_rag(book)
        sem = asyncio.Semaphore(self.workers)
        out: dict[str, str] = {}
        try:
            res = rag.initialize_storages()
            if asyncio.iscoroutine(res):
                await res
            init_status = getattr(rag, "initialize_pipeline_status", None)
            if callable(init_status):
                try:
                    r2 = init_status()
                    if asyncio.iscoroutine(r2):
                        await r2
                except Exception:
                    pass
            done = 0

            async def _one(qid: str, query: str, keywords: list[str]) -> None:
                kw = list(keywords or [])
                if self.keyword_mode == "local" and not kw:
                    kw = _local_keywords(query)
                async with sem:
                    ctx = await rag.aquery(
                        query,
                        param=QueryParam(
                            mode="local",
                            only_need_context=True,
                            enable_rerank=self.rerank_enabled,
                            chunk_top_k=self.rerank_chunk_top_k,
                            hl_keywords=[],
                            ll_keywords=kw if self.keyword_mode == "local" else [],
                        ),
                    )
                ctx_text = str(ctx or "")
                out[qid] = ctx_text
                if on_context is not None:
                    try:
                        on_context(qid, ctx_text)
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[LightRAG] on_context 回调异常：{type(exc).__name__}: {exc}",
                            file=sys.stderr, flush=True,
                        )
                nonlocal done
                done += 1
                with self._stats_lock:
                    self._query_stats["queries"] += 1
                    self._query_stats[f"keyword_mode_{self.keyword_mode}"] += 1
                if done == len(pairs) or done % 5 == 0:
                    print(f"[LightRAG] 工作区 {book} 检索 {done}/{len(pairs)}", file=sys.stderr, flush=True)

            await asyncio.gather(*[_one(qid, q, kws) for qid, q, kws in pairs])
        finally:
            try:
                fin = getattr(rag, "finalize_storages", None)
                if callable(fin):
                    r = fin()
                    if asyncio.iscoroutine(r):
                        await r
            except Exception:
                pass
            # 取消 LightRAG 全局 worker 后台任务，避免事件循环关闭时报错
            try:
                cur = asyncio.current_task()
                pending = [t for t in asyncio.all_tasks() if t is not cur and not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            except Exception:
                pass
        return out

    def _prepare_pairs(self, questions: list[dict]) -> tuple[dict[str, list[tuple[str, str, list[str]]]], dict[str, list[str]]]:
        per_book: dict[str, list[tuple[str, str, list[str]]]] = {}
        q_books: dict[str, list[str]] = {}
        for q in questions:
            qid = str(q.get("id"))
            books = select_books(q)
            q_books[qid] = books
            query = f"{q.get('vignette') or ''}\n问题：{q.get('question') or ''}"
            keywords = _local_keywords(query, q.get("guidelines") or []) if self.keyword_mode == "local" else []
            for b in books:
                per_book.setdefault(b, []).append((qid, query, keywords))
        return per_book, q_books

    def stats(self) -> dict:
        with self._stats_lock:
            r_out = dict(self._rerank_stats)
            q_out = dict(self._query_stats)
        return {
            "keyword_mode": self.keyword_mode,
            "queries": q_out,
            "rerank_enabled": self.rerank_enabled,
            "rerank_model": self.rerank_model or _sf_rerank_settings()[2],
            "rerank_chunk_top_k": self.rerank_chunk_top_k,
            "rerank_candidates": self.rerank_candidates,
            "rerank_doc_chars": self.rerank_doc_chars,
            "rerank_tpm_limit": self.rerank_tpm,
            "rerank_min_score": self.rerank_min_score,
            "rerank": r_out,
        }

    def _generate_one(
        self, q: dict, context: str, used_books: list[str], warnings: list[str],
    ) -> dict:
        t0 = time.time()
        try:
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
                    "books": used_books, "warnings": warnings[:5],
                    "context_chars": len(context), "raw_content": raw[:2000],
                }
                return make_row(self.system, q, unified, elapsed=time.time() - t0, extra=extra)
            except Exception as exc:  # noqa: BLE001
                return make_row(
                    self.system, q,
                    {"answer": f"统一回答器失败：{exc}", "confidence": 0.0,
                     "executable": False, "safe_exit": True, "audit_trail": []},
                    elapsed=time.time() - t0,
                    extra={"books": used_books, "context_chars": len(context), "warnings": warnings[:5]},
                    error=f"answer_error:{type(exc).__name__}: {exc}"[:500],
                )
        except Exception as exc:  # noqa: BLE001
            return error_row(self.system, q, f"{type(exc).__name__}: {exc}", elapsed=time.time() - t0)

    def run(self, questions: list[dict]) -> list[dict]:
        if not questions:
            return []
        per_book, q_books = self._prepare_pairs(questions)
        retrieved: dict[str, dict[str, str]] = {}
        book_finished: set[str] = set()
        submitted: set[str] = set()
        rows: list[dict] = []
        futures: dict[Any, dict] = {}
        submit_lock = threading.RLock()
        pool = ThreadPoolExecutor(max_workers=min(self.workers, len(questions)))

        def _on_done(fut, q: dict) -> None:
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                row = error_row(self.system, q, f"{type(exc).__name__}: {exc}")
            with self._row_lock:
                rows.append(row)
            if self.on_result:
                self.on_result(row)

        def _build_context(qid: str) -> tuple[str, list[str], list[str]]:
            books = q_books.get(qid, [])
            parts: list[str] = []
            used: list[str] = []
            warnings: list[str] = []
            for b in books:
                ctx = str((retrieved.get(b) or {}).get(qid) or "").strip()
                if ctx:
                    parts.append(f"===== LightRAG local 工作区 {b} =====\n{ctx}")
                    used.append(b)
                else:
                    warnings.append(f"{b}: empty context")
            if not used and not warnings:
                warnings.append("no_retrieval_context")
            return "\n\n".join(parts), used, warnings

        def _submit_ready() -> None:
            with submit_lock:
                for q in questions:
                    qid = str(q.get("id"))
                    if qid in submitted:
                        continue
                    books = q_books.get(qid, [])
                    # 单工作区题：检索到一个就提交一个；多工作区题：所需工作区的该题上下文都到齐，
                    # 或某工作区已经结束（失败/未返回则该部分记 warning）后提交。
                    if not all(
                        (qid in (retrieved.get(b) or {})) or (b in book_finished)
                        for b in books
                    ):
                        continue
                    context, used, warnings = _build_context(qid)
                    submitted.add(qid)
                    fut = pool.submit(self._generate_one, q, context, used, warnings)
                    futures[fut] = q
                    fut.add_done_callback(lambda f, qq=q: _on_done(f, qq))

        def _on_context(book: str, qid: str, ctx: str) -> None:
            with submit_lock:
                retrieved.setdefault(book, {})[qid] = ctx
            _submit_ready()

        try:
            # 按工作区顺序检索（LightRAG 共享存储同时只允许一个活动实例）；
            # 但是一旦某题的所需工作区都检索完，立刻提交统一回答器，
            # 让回答生成与下一个工作区检索重叠，同时进度条逐题前进。
            for book, pairs in per_book.items():
                print(
                    f"[LightRAG] 加载工作区 kg2_{book}（{len(pairs)} 个查询，"
                    f"关键词模式={self.keyword_mode}）...",
                    file=sys.stderr, flush=True,
                )
                try:
                    with submit_lock:
                        retrieved.setdefault(book, {})
                    got = asyncio.run(
                        self._retrieve_book(
                            book, pairs,
                            on_context=lambda qid, ctx, b=book: _on_context(b, qid, ctx),
                        )
                    )
                    with submit_lock:
                        retrieved[book] = dict(got)
                        book_finished.add(book)
                    print(
                        f"[LightRAG] 工作区 {book} 检索完成：{len(got)}/{len(pairs)}",
                        file=sys.stderr, flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[LightRAG] 工作区 {book} 检索失败：{type(exc).__name__}: {exc}",
                        file=sys.stderr, flush=True,
                    )
                    with submit_lock:
                        retrieved.setdefault(book, {})
                        book_finished.add(book)
                _submit_ready()
            _submit_ready()
            for fut in list(futures):
                try:
                    fut.result()
                except Exception:  # noqa: BLE001
                    pass
        finally:
            pool.shutdown(wait=True)
        return rows
