# -*- coding: utf-8 -*-
"""VDH-Low 推理证据层：本地 Embedding/Reranker/Decision + 持久化超图向量库检索。

所有结构都是**查询期只读**：
* 不修改 ``data/超图_智能体.json``，不写回任何图；
* 向量数据库由 ``向量库.py`` 持久化在 ``data/向量库/``，服务后续检索；
* Embedding / Reranker / Decision 复用 ``hgx.本地模型`` 中 ENV 配置的客户端。

三个本地服务的职责严格区分：
* Embedding：把问题/患者描述与超边/变量节点映射到向量，查向量库做高召回；
* Reranker：对候选证据/规则做精排；
* Decision（Jev）：只对局部语义条件做 supported/contradicted/not_documented 判别，
  不决定最终冲突裁决与可执行标记。
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import 配置 as config
from ..本地模型 import Services, cosine  # noqa: F401 - cosine 兼容旧导入
from .向量库 import 超图向量库


@dataclass
class 证据项:
    id: str
    recommendation_id: str
    guideline: str
    section: str
    kind: str
    risk: str
    text: str
    quote: str
    tail_vars: tuple[str, ...] = ()
    embed_score: float = 0.0
    rerank_score: float | None = None
    score: float = 0.0

    def as_evidence(self) -> dict:
        return {
            "type": "evidence",
            "quote": self.quote or self.text,
            "section_path": [self.guideline] + ([self.section] if self.section else []),
            "document": "",
            "rule_id": self.id,
            "recommendation_id": self.recommendation_id,
            "kind": self.kind,
            "guideline": self.guideline,
        }


class 本地NLP服务:
    """线程安全地封装 ENV 中的本地 Embedding / Reranker / Decision。"""

    def __init__(self, *, use_cache: bool = True) -> None:
        self.services = Services(use_cache=use_cache)
        self._lock = threading.RLock()
        self.stats = {
            "embedding_calls": 0,
            "rerank_calls": 0,
            "decision_calls": 0,
            "embedding_cached": 0,
            "rerank_cached": 0,
            "decision_cached": 0,
        }
        # 若端点不支持某原语，第一次失败后在本次运行内直接走回退，避免反复重试拖慢
        self._primitive_supported = {"noul": True, "score": True}

    def close(self) -> None:
        try:
            self.services.close()
        except Exception:  # noqa: BLE001
            pass

    def health(self, check_decision: bool = True) -> dict:
        with self._lock:
            out = self.services.health(check_decision=check_decision)
        return out

    def embed(self, texts: list[str], *, batch_size: int = 8) -> list[list[float]]:
        with self._lock:
            before_calls = self.services.embed.calls
            before_cached = self.services.embed.cached
            vecs = self.services.embed.embed(texts, batch_size=max(1, int(batch_size)))
            self.stats["embedding_calls"] += self.services.embed.calls - before_calls
            self.stats["embedding_cached"] += self.services.embed.cached - before_cached
            return vecs

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text], batch_size=1)[0]

    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[dict]:
        if not documents:
            return []
        with self._lock:
            before_calls = self.services.rerank.calls
            before_cached = self.services.rerank.cached
            out = self.services.rerank.rerank(query, documents, top_n=top_n)
            self.stats["rerank_calls"] += self.services.rerank.calls - before_calls
            self.stats["rerank_cached"] += self.services.rerank.cached - before_cached
            return out

    def decide(self, state: str, question: str, options: dict[str, str]) -> dict:
        with self._lock:
            before_calls = self.services.decision.calls
            before_cached = self.services.decision.cached
            out = self.services.decision.choose(state, question, options)
            self.stats["decision_calls"] += self.services.decision.calls - before_calls
            self.stats["decision_cached"] += self.services.decision.cached - before_cached
            return out

    def noul(self, state: str, statement: str, *, instructions: str = "") -> float:
        """Noul 原语：返回陈述成立（Yes）的概率 p ∈ [0,1]，近 0.5 代表模棱两可。

        端点不支持 Noul 时自动回退到二选一 Choice 概率，保证不同部署均可运行。
        """
        if self._primitive_supported.get("noul", True):
            with self._lock:
                before_calls = self.services.decision.calls
                before_cached = self.services.decision.cached
                try:
                    p = self.services.decision.noul(state, statement, instructions=instructions)
                    self.stats["decision_calls"] += self.services.decision.calls - before_calls
                    self.stats["decision_cached"] += self.services.decision.cached - before_cached
                    return max(0.0, min(1.0, float(p)))
                except Exception:  # noqa: BLE001
                    self.stats["decision_calls"] += self.services.decision.calls - before_calls
                    self.stats["decision_cached"] += self.services.decision.cached - before_cached
                    self._primitive_supported["noul"] = False
        # 回退：二选一 Choice 取 supported 概率
        options = {
            "supported": "陈述成立 / Yes",
            "not_supported": "陈述不成立 / No",
        }
        q = (instructions + "\n" + statement).strip() if instructions else statement
        ans = self.decide(state, q, options)
        probs = ans.get("probabilities") or {}
        p_sup = probs.get("supported")
        if p_sup is not None:
            return max(0.0, min(1.0, float(p_sup)))
        conf = float(ans.get("confidence") or 0.5)
        label = str(ans.get("label") or "").strip().lower()
        return max(0.0, min(1.0, conf if label == "supported" else 1.0 - conf))

    def score(self, state: str, rubric: list[str], *, instructions: str = "") -> dict | None:
        """Score 原语：返回 {"score": 0..len(rubric)-1 的期望值, ...}；不支持时返回 None。"""
        if not self._primitive_supported.get("score", True):
            return None
        with self._lock:
            before_calls = self.services.decision.calls
            before_cached = self.services.decision.cached
            try:
                out = self.services.decision.score(state, rubric, instructions=instructions)
                self.stats["decision_calls"] += self.services.decision.calls - before_calls
                self.stats["decision_cached"] += self.services.decision.cached - before_cached
                return out
            except Exception:  # noqa: BLE001
                self.stats["decision_calls"] += self.services.decision.calls - before_calls
                self.stats["decision_cached"] += self.services.decision.cached - before_cached
                self._primitive_supported["score"] = False
                return None


class 规则证据库:
    """基于现有超图 + 持久化向量库的只读规则/证据检索库。"""

    def __init__(
        self,
        graph_path: Path | None = None,
        *,
        nlp: 本地NLP服务 | None = None,
        use_rerank: bool = True,
        index_dir: Path | None = None,
        vector_db: 超图向量库 | None = None,
        auto_build: bool = True,
        db_dir: Path | None = None,
    ) -> None:
        self.graph_path = Path(graph_path or config.GRAPH_AGENT_JSON)
        self.nlp = nlp or 本地NLP服务()
        self.use_rerank = bool(use_rerank)
        self.index_dir = Path(index_dir or (config.CACHE_DIR / "vdh_low"))
        self.vector_db = vector_db or 超图向量库(
            self.graph_path,
            db_dir=db_dir or (config.DATA_DIR / "向量库"),
            nlp=self.nlp,
        )
        # 确保持久化向量库存在且与当前图哈希/模型一致
        self.vector_db.ensure(build_if_missing=auto_build)
        self._lock = threading.RLock()
        self._items: list[证据项] = []
        self._by_id: dict[str, 证据项] = {}
        self._by_rec: dict[str, list[证据项]] = {}
        self._load_graph()

    def _load_graph(self) -> None:
        raw = json.loads(self.graph_path.read_text(encoding="utf-8"))
        recs_raw = json.loads(config.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))
        recs = recs_raw.get("recommendations") if isinstance(recs_raw, dict) else recs_raw
        rec_sections: dict[str, str] = {}
        for rec in recs or []:
            rid = str(rec.get("id") or "")
            if rid:
                rec_sections[rid] = str(rec.get("section") or "")
        for e in raw.get("hyperedges") or []:
            eid = str(e.get("id") or "")
            if not eid:
                continue
            rid = str(e.get("recommendation_id") or "")
            text = str(e.get("text") or e.get("support_text") or e.get("head", {}).get("quote") or "").strip()
            if not text:
                continue
            quote = str(e.get("text") or e.get("support_text") or "").strip()
            tail_vars = tuple(sorted({str(a.get("var") or "") for a in (e.get("tail") or []) if a.get("var")}))
            item = 证据项(
                id=eid,
                recommendation_id=rid,
                guideline=str(e.get("guideline") or ""),
                section=str(e.get("section") or rec_sections.get(rid) or ""),
                kind=str(e.get("kind") or "rule"),
                risk=str(e.get("risk_level") or ""),
                text=text,
                quote=quote or text,
                tail_vars=tail_vars,
            )
            self._items.append(item)
            self._by_id[eid] = item
            if rid:
                self._by_rec.setdefault(rid, []).append(item)

    @property
    def items(self) -> list[证据项]:
        return self._items

    def get(self, edge_id: str) -> 证据项 | None:
        return self._by_id.get(edge_id)

    def by_recommendation(self, rec_id: str) -> list[证据项]:
        return self._by_rec.get(rec_id, [])

    def stats(self) -> dict:
        return {
            "edges": len(self._items),
            "recommendations": len(self._by_rec),
            "vector_db": self.vector_db.stats(),
        }

    def search_nodes(self, query: str, *, top_k: int = 10) -> list[dict]:
        return self.vector_db.search_nodes(query, top_k=top_k)

    def search(
        self,
        query: str,
        *,
        facts: dict[str, Any] | None = None,
        top_k: int = 12,
        semantic_candidates: int = 36,
        rerank_candidates: int = 16,
    ) -> list[证据项]:
        """向量数据库高召回（超边+变量节点）→ 结构/事实加权 → 本地 Reranker 精排。"""
        facts = facts or {}
        qvec = self.nlp.embed_one(query)
        edge_hits = self.vector_db.search_edges(query_vector=qvec, top_k=max(1, int(semantic_candidates)))
        node_hits = self.vector_db.search_nodes(query_vector=qvec, top_k=12)
        scores: dict[str, float] = {str(h["id"]): float(h.get("score") or 0.0) for h in edge_hits}
        query_vars: set[str] = {
            str((h.get("metadata") or {}).get("var") or h.get("id") or "")
            for h in node_hits[:10]
            if str((h.get("metadata") or {}).get("var") or h.get("id") or "")
        }
        fact_vars = set(facts)
        ranked: list[tuple[float, int]] = []
        for idx, item in enumerate(self._items):
            if item.id not in scores:
                continue
            base = float(scores.get(item.id, -2.0))
            overlap = len(fact_vars.intersection(item.tail_vars))
            var_overlap = len(query_vars.intersection(item.tail_vars))
            combined = base + 0.025 * min(overlap, 6) + 0.018 * min(var_overlap, 4)
            ranked.append((combined, idx))
        ranked.sort(key=lambda x: -x[0])
        cand_indices: list[int] = []
        seen: set[int] = set()
        for _, idx in ranked[: max(1, int(semantic_candidates))]:
            if idx not in seen:
                cand_indices.append(idx)
                seen.add(idx)
        # 结构上高事实重叠但向量排名靠后的规则也纳入精排候选
        by_overlap = sorted(
            range(len(self._items)),
            key=lambda i: (-len(fact_vars.intersection(self._items[i].tail_vars)), -scores.get(self._items[i].id, -2.0)),
        )
        for idx in by_overlap[:6]:
            if not fact_vars.intersection(self._items[idx].tail_vars):
                break
            if idx not in seen:
                cand_indices.append(idx)
                seen.add(idx)
        cand_cap = max(4, min(int(rerank_candidates), 16))
        cand_indices = cand_indices[:cand_cap]
        chosen: list[证据项] = []
        rerank_scores: dict[int, float] = {}
        if self.use_rerank and cand_indices:
            docs = [(self._items[i].text or "")[:320] for i in cand_indices]
            rerank_query = query + "\n患者结构化事实：" + json.dumps(facts, ensure_ascii=False, sort_keys=True)
            try:
                rres = self.nlp.rerank(rerank_query, docs, top_n=min(max(top_k, 12), len(docs)))
                for r in rres:
                    j = int(r.get("index", -1))
                    if 0 <= j < len(cand_indices):
                        rerank_scores[cand_indices[j]] = float(r.get("score", 0.0))
            except Exception:  # noqa: BLE001 - 保留向量召回回退
                rerank_scores = {}
        for idx in cand_indices:
            base = self._items[idx]
            item = 证据项(
                id=base.id, recommendation_id=base.recommendation_id,
                guideline=base.guideline, section=base.section, kind=base.kind,
                risk=base.risk, text=base.text, quote=base.quote,
                tail_vars=base.tail_vars,
            )
            emb = scores.get(base.id)
            item.embed_score = float(emb if emb is not None else -2.0)
            if rerank_scores:
                if idx not in rerank_scores:
                    continue
                item.rerank_score = float(rerank_scores[idx])
                item.score = item.rerank_score
                chosen.append(item)
            else:
                item.rerank_score = None
                item.score = item.embed_score
                chosen.append(item)
        if rerank_scores:
            chosen.sort(key=lambda it: -(it.rerank_score if it.rerank_score is not None else -1e9))
        else:
            chosen.sort(key=lambda it: -it.score)
        out: list[证据项] = []
        seen_key: set[tuple[str, str]] = set()
        for it in chosen:
            key = (it.recommendation_id or it.id, it.kind)
            if key in seen_key and len(out) >= max(1, top_k // 2):
                continue
            seen_key.add(key)
            out.append(it)
            if len(out) >= top_k:
                break
        return out

    def evidence_packet(
        self,
        query: str,
        *,
        facts: dict[str, Any] | None = None,
        top_k: int = 8,
        exclude_ids: set[str] | None = None,
        max_chars: int = 3200,
    ) -> list[dict]:
        """只读证据包：用持久化向量库再召回规则原文 + quote + section。

        不写回图、不改规则、不调用生成式 LLM；给 VDH Tail 的额外只读证据集合。
        """
        query = str(query or "")
        if not query.strip():
            return []
        top_k = max(0, int(top_k))
        if top_k <= 0:
            return []
        exclude = {str(x) for x in (exclude_ids or set())}
        facts = facts or {}
        fact_vars = set(facts)
        qvec = self.nlp.embed_one(query)
        hits = self.vector_db.search_edges(
            query_vector=qvec, top_k=max(24, top_k * 4)
        )
        items: list[tuple[float, 证据项 | None, dict]] = []
        for hit in hits:
            eid = str(hit.get("id") or "")
            if not eid or eid in exclude:
                continue
            item = self._by_id.get(eid)
            meta = hit.get("metadata") or {}
            overlap = len(fact_vars.intersection(item.tail_vars)) if item else 0
            score = float(hit.get("score") or 0.0) + 0.03 * min(overlap, 6)
            items.append((score, item, meta))
        items.sort(key=lambda x: -x[0])
        out: list[dict] = []
        seen: set[str] = set()
        for score, item, meta in items:
            if item is None or item.id in seen:
                continue
            seen.add(item.id)
            guideline = item.guideline or str(meta.get("guideline") or "")
            section = item.section or str(meta.get("section") or "")
            text = str(item.text or "")[:max_chars]
            quote = str(item.quote or item.text or "")[:max_chars]
            if not quote:
                quote = text
            section_path = [x for x in (guideline, section) if str(x).strip()]
            out.append({
                "id": item.id,
                "recommendation_id": item.recommendation_id,
                "guideline": guideline,
                "section": section,
                "section_path": section_path,
                "kind": item.kind,
                "risk_level": item.risk,
                "text": text,
                "quote": quote,
                "embed_score": round(float(score), 5),
                "tail_vars": list(item.tail_vars)[:16],
                "source": "只读向量库/超图 evidence_packet",
            })
            if len(out) >= top_k:
                break
        return out
