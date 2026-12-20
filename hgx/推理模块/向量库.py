# -*- coding: utf-8 -*-
"""HyperGraph 持久化向量数据库：超边 + 变量节点。

设计
====
* 数据源：现有的编译超图（默认 ``data/超图_智能体.json``），不增删图内容。
* 内容：
  - 超边向量：每条规则的 ``text``（含 head/tail 语义）；
  - 节点向量：规则中出现的每个变量（变量名 + 变量表描述 + alias + 相关原文线索）。
* Embedding：使用 ENV 配置的本地模型（默认 Ollama ``qwen3-embedding:8b``）。
* 存储：``data/向量库/<图名>_向量.npz`` + ``<图名>_元数据.json``；
  按内容哈希增量复用，支持原子更新；加载后可做超边/节点/混合检索。
* 复用：``hGx.推理模块.推理证据`` 的规则检索直接走该向量库；
  也可单独作为后续 GraphRAG/LightRAG 风格检索的基础库。

命令行：
    python main.py 向量库 build
    python main.py 向量库 status
    python main.py 向量库 search --query "房颤合并心衰如何控制心率" --top-k 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None

from .. import 配置 as config
from ..变量表 import CORE
from ..本地模型 import Services, cosine

DB_VERSION = "vdh-hg-vector-db-v1"
ROOT = Path(__file__).resolve().parent.parent.parent


def _sha(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def _normalize_text(text: Any) -> str:
    return " ".join(str(text or "").split())


def _load_embedding_service(nlp: Any | None = None) -> Any:
    """复用推理服务的 nlp（有 embed/embed_one）或单独创建本地 Embedding。"""
    if nlp is not None and hasattr(nlp, "embed") and hasattr(nlp, "embed_one"):
        return nlp
    return _仅嵌入服务()


class _仅嵌入服务:
    def __init__(self, *, use_cache: bool = True) -> None:
        self.services = Services(use_cache=use_cache)

    def embed(self, texts: list[str], *, batch_size: int = 8) -> list[list[float]]:
        return self.services.embed.embed(texts, batch_size=max(1, int(batch_size)))

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text], batch_size=1)[0]

    def close(self) -> None:
        try:
            self.services.decision.close()
        except Exception:  # noqa: BLE001
            pass


def _db_paths(graph_path: Path, db_dir: Path) -> tuple[Path, Path]:
    stem = graph_path.stem or "超图"
    return db_dir / f"{stem}_向量.npz", db_dir / f"{stem}_元数据.json"


def _graph_hash(graph_path: Path) -> str:
    h = hashlib.sha256()
    with graph_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class 条目:
    id: str
    kind: str  # edge | node
    text: str
    metadata: dict[str, Any]
    text_hash: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "metadata": self.metadata,
            "text_hash": self.text_hash,
        }


def _extract_edges(graph: dict[str, Any], rec_sections: dict[str, str]) -> list[条目]:
    out: list[条目] = []
    for e in graph.get("hyperedges") or []:
        eid = str(e.get("id") or "")
        if not eid:
            continue
        text = _normalize_text(e.get("text") or e.get("support_text") or "")
        if not text:
            quote = _normalize_text((e.get("head") or {}).get("quote") or "")
            text = quote or eid
        rid = str(e.get("recommendation_id") or "")
        meta = {
            "id": eid,
            "recommendation_id": rid,
            "guideline": str(e.get("guideline") or ""),
            "section": str(e.get("section") or rec_sections.get(rid) or ""),
            "kind": str(e.get("kind") or "rule"),
            "risk_level": str(e.get("risk_level") or ""),
            "tail_vars": sorted({str(a.get("var") or "") for a in (e.get("tail") or []) if a.get("var")}),
            "head_var": str((e.get("head") or {}).get("var") or ""),
            "head_value": (e.get("head") or {}).get("value"),
        }
        out.append(条目(id=eid, kind="edge", text=text, metadata=meta, text_hash=_sha(text)))
    return out


def _extract_nodes(graph: dict[str, Any]) -> list[条目]:
    var_stats: dict[str, dict[str, Any]] = {}
    for e in graph.get("hyperedges") or []:
        quotes: list[str] = []
        for a in e.get("tail") or []:
            var = str(a.get("var") or "").strip()
            if not var:
                continue
            st = var_stats.setdefault(var, {"tail_count": 0, "head_count": 0, "quotes": [], "guidelines": Counter()})
            st["tail_count"] += 1
            q = _normalize_text(a.get("quote") or e.get("text") or "")
            if q and q not in st["quotes"] and len(st["quotes"]) < 4:
                st["quotes"].append(q[:220])
            if e.get("guideline"):
                st["guidelines"][str(e.get("guideline"))] += 1
        hvar = str((e.get("head") or {}).get("var") or "").strip()
        if hvar:
            st = var_stats.setdefault(hvar, {"tail_count": 0, "head_count": 0, "quotes": [], "guidelines": Counter()})
            st["head_count"] += 1
            if e.get("guideline"):
                st["guidelines"][str(e.get("guideline"))] += 1
    # 兼容图里如有显式 variables 字段（list/dict）
    variables = graph.get("variables")
    if isinstance(variables, dict):
        variables = list(variables.values())
    for v in variables or []:
        if not isinstance(v, dict):
            continue
        name = str(v.get("name") or "").strip()
        if not name:
            continue
        st = var_stats.setdefault(name, {"tail_count": 0, "head_count": 0, "quotes": [], "guidelines": Counter()})
        for a in v.get("aliases") or []:
            st.setdefault("extra_aliases", []).append(str(a))
        if v.get("description"):
            st["extra_description"] = str(v.get("description"))
    out: list[条目] = []
    for var, st in sorted(var_stats.items()):
        core = CORE.get(var) or {}
        label = str(core.get("description") or st.get("extra_description") or "")
        vtype = str(core.get("vtype") or "")
        unit = str(core.get("unit") or "")
        aliases = list(core.get("aliases") or []) + list(st.get("extra_aliases") or [])
        aliases = sorted({str(x) for x in aliases if str(x)})[:12]
        values = core.get("values") or []
        quotes = list(st.get("quotes") or [])
        text_parts = [f"变量 {var}"]
        if label:
            text_parts.append(f"含义 {label}")
        if vtype:
            text_parts.append(f"类型 {vtype}")
        if unit:
            text_parts.append(f"单位 {unit}")
        if aliases:
            text_parts.append("别名 " + ", ".join(aliases))
        if values:
            text_parts.append("取值 " + ", ".join(str(x) for x in values[:16]))
        if quotes:
            text_parts.append("原文线索 " + " ; ".join(quotes[:3]))
        text = _normalize_text("；".join(text_parts))
        meta = {
            "var": var,
            "label": label,
            "vtype": vtype,
            "unit": unit,
            "values": list(values)[:20],
            "aliases": aliases,
            "tail_count": int(st.get("tail_count") or 0),
            "head_count": int(st.get("head_count") or 0),
            "guidelines": dict(st.get("guidelines") or {}),
            "quotes": quotes,
        }
        out.append(条目(id=var, kind="node", text=text, metadata=meta, text_hash=_sha(text)))
    return out


class 超图向量库:
    """超图超边 + 变量节点的持久化向量索引。"""

    def __init__(
        self,
        graph_path: Path | None = None,
        *,
        db_dir: Path | None = None,
        nlp: Any | None = None,
        use_seed: bool = True,
        cache_embeddings: bool = True,
    ) -> None:
        self.graph_path = Path(graph_path or config.GRAPH_AGENT_JSON)
        self.db_dir = Path(db_dir or (config.DATA_DIR / "向量库"))
        self.nlp = _load_embedding_service(nlp)
        self.use_seed = bool(use_seed)
        self.cache_embeddings = bool(cache_embeddings)
        self.vector_file, self.meta_file = _db_paths(self.graph_path, self.db_dir)
        self._lock = threading.RLock()
        self._edge_items: list[条目] = []
        self._node_items: list[条目] = []
        self._edge_vecs = None
        self._node_vecs = None
        self._edge_index: dict[str, int] = {}
        self._node_index: dict[str, int] = {}
        self._meta: dict[str, Any] = {}

    # ------------------------------ 读取/构建 ------------------------------
    def _load_graph_items(self) -> tuple[list[条目], list[条目]]:
        raw = json.loads(self.graph_path.read_text(encoding="utf-8"))
        recs_raw = json.loads(config.RECOMMENDATIONS_JSON.read_text(encoding="utf-8"))
        recs = recs_raw.get("recommendations") if isinstance(recs_raw, dict) else recs_raw
        rec_sections: dict[str, str] = {}
        for r in recs or []:
            rid = str(r.get("id") or "")
            if rid:
                rec_sections[rid] = str(r.get("section") or "")
        return _extract_edges(raw, rec_sections), _extract_nodes(raw)

    def _old_vector_map(self) -> dict[str, list[float]]:
        """可选：复用历史规则向量缓存，避免重复嵌入。"""
        if not self.use_seed or _np is None:
            return {}
        seeds: list[Path] = []
        env_path = os.environ.get("VDH_VECTOR_SEED_RULE_NPZ")
        if env_path:
            seeds.append(Path(env_path))
        seeds.extend(sorted((config.CACHE_DIR / "vdh_low").glob("规则向量_*.npz")))
        out: dict[str, list[float]] = {}
        for p in seeds:
            if not p.exists():
                continue
            try:
                z = _np.load(p)
                if "vectors" not in z or "ids" not in z:
                    continue
                vecs = z["vectors"].astype("float32")
                ids = [str(x) for x in z["ids"].tolist()]
                for i, eid in enumerate(ids):
                    if eid not in out and i < len(vecs):
                        out[eid] = vecs[i].tolist()
            except Exception:  # noqa: BLE001
                continue
        return out

    def _load_existing(self) -> tuple[list[条目], list[条目], dict[str, list[float]], dict[str, list[float]], dict]:
        """读取已有 DB，返回 (旧边条目, 旧节点条目, 边向量字典, 节点向量字典, 旧 meta)。"""
        if not (self.vector_file.exists() and self.meta_file.exists()):
            return [], [], {}, {}, {}
        try:
            meta = json.loads(self.meta_file.read_text(encoding="utf-8"))
            if meta.get("version") != DB_VERSION:
                return [], [], {}, {}, {}
            if _np is None:
                return [], [], {}, {}, {}
            z = _np.load(self.vector_file)
            e_meta = meta.get("edges") or []
            n_meta = meta.get("nodes") or []
            e_vecs = z["edge_vectors"].astype("float32") if "edge_vectors" in z else _np.zeros((0, 0), dtype="float32")
            n_vecs = z["node_vectors"].astype("float32") if "node_vectors" in z else _np.zeros((0, 0), dtype="float32")
            if len(e_meta) != len(e_vecs) or len(n_meta) != len(n_vecs):
                return [], [], {}, {}, {}
            edge_items = [条目(id=str(x["id"]), kind="edge", text=str(x.get("text") or ""),
                               metadata=x.get("metadata") or {}, text_hash=str(x.get("text_hash") or ""))
                          for x in e_meta]
            node_items = [条目(id=str(x["id"]), kind="node", text=str(x.get("text") or ""),
                               metadata=x.get("metadata") or {}, text_hash=str(x.get("text_hash") or ""))
                          for x in n_meta]
            e_map = {edge_items[i].id: e_vecs[i].tolist() for i in range(len(edge_items))}
            n_map = {node_items[i].id: n_vecs[i].tolist() for i in range(len(node_items))}
            return edge_items, node_items, e_map, n_map, meta
        except Exception:  # noqa: BLE001
            return [], [], {}, {}, {}

    def build(self, *, force: bool = False, progress: bool = True) -> dict:
        """构建/增量更新向量库；已有内容按文本哈希复用。"""
        with self._lock:
            t0 = time.time()
            if _np is None:
                raise RuntimeError("需要 numpy 才能构建向量库")
            edges, nodes = self._load_graph_items()
            model = str(getattr(getattr(self.nlp, "services", None), "settings", None).embed_model
                        if getattr(getattr(self.nlp, "services", None), "settings", None) is not None else "unknown")
            old_e_items, old_n_items, old_e_map, old_n_map, old_meta = ([], [], {}, {}, {})
            if not force:
                old_e_items, old_n_items, old_e_map, old_n_map, old_meta = self._load_existing()
                old_model = old_meta.get("model")
                if old_meta and old_model and old_model != model:
                    old_e_items = old_n_items = []
                    old_e_map = old_n_map = {}
            # hash -> old vector（只复用同 model、同内容文本）
            reuse_edges: dict[str, list[float]] = {}
            reuse_nodes: dict[str, list[float]] = {}
            for it in old_e_items:
                if it.text_hash and it.id in old_e_map:
                    reuse_edges[it.text_hash] = old_e_map[it.id]
            for it in old_n_items:
                if it.text_hash and it.id in old_n_map:
                    reuse_nodes[it.text_hash] = old_n_map[it.id]
            seed_map = self._old_vector_map() if not old_meta else {}

            def _vecs_for(items: list[条目], kind: str) -> tuple[list[list[float]], int, int]:
                out: list[list[float] | None] = [None] * len(items)
                need: list[int] = []
                reused = 0
                for i, it in enumerate(items):
                    if kind == "edge" and it.text_hash in reuse_edges:
                        out[i] = reuse_edges[it.text_hash]
                        reused += 1
                    elif kind == "node" and it.text_hash in reuse_nodes:
                        out[i] = reuse_nodes[it.text_hash]
                        reused += 1
                    elif kind == "edge" and it.id in seed_map and len(seed_map[it.id]) == 4096:
                        out[i] = seed_map[it.id]
                        reused += 1
                    else:
                        need.append(i)
                embedded = 0
                if need:
                    # 本地 Ollama qwen3-embedding 单条请求反而显著快于批量请求（实测 batch=1 更稳）
                    batch = max(1, int(os.environ.get("VDH_VECTOR_EMBED_BATCH", os.environ.get("VDH_LOW_EMBED_BATCH", "1"))))
                    for start in range(0, len(need), batch):
                        idxs = need[start:start + batch]
                        texts = [items[i].text for i in idxs]
                        vecs = self.nlp.embed(texts, batch_size=batch)
                        for j, vec in zip(idxs, vecs):
                            out[j] = vec
                            embedded += 1
                        if progress and (start // batch + 1) % 5 == 0:
                            print(f"[向量库] {kind} {start + len(idxs)}/{len(need)}", flush=True)
                if any(v is None for v in out):
                    raise RuntimeError(f"{kind} 向量构建不完整")
                return [list(v) for v in out], reused, embedded

            e_vecs, e_reused, e_embedded = _vecs_for(edges, "edge")
            n_vecs, n_reused, n_embedded = _vecs_for(nodes, "node")
            self._edge_items, self._node_items = edges, nodes
            self._edge_vecs = _np.asarray(e_vecs, dtype="float32") if e_vecs else _np.zeros((0, 0), dtype="float32")
            self._node_vecs = _np.asarray(n_vecs, dtype="float32") if n_vecs else _np.zeros((0, 0), dtype="float32")
            self._edge_index = {it.id: i for i, it in enumerate(edges)}
            self._node_index = {it.id: i for i, it in enumerate(nodes)}
            dim = int(self._edge_vecs.shape[1]) if len(edges) and self._edge_vecs.ndim == 2 else (
                int(self._node_vecs.shape[1]) if len(nodes) else 0)
            meta = {
                "version": DB_VERSION,
                "graph_path": str(self.graph_path),
                "graph_hash": _graph_hash(self.graph_path),
                "model": model,
                "dim": dim,
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "edges": [{"id": it.id, "text": it.text, "metadata": it.metadata, "text_hash": it.text_hash} for it in edges],
                "nodes": [{"id": it.id, "text": it.text, "metadata": it.metadata, "text_hash": it.text_hash} for it in nodes],
                "stats": {
                    "edges": len(edges), "nodes": len(nodes),
                    "reused_edges": e_reused, "embedded_edges": e_embedded,
                    "reused_nodes": n_reused, "embedded_nodes": n_embedded,
                    "dim": dim, "build_seconds": round(time.time() - t0, 2),
                },
            }
            self._meta = meta
            self.db_dir.mkdir(parents=True, exist_ok=True)
            tmp_npz = self.vector_file.with_suffix(".tmp.npz")
            _np.savez_compressed(
                tmp_npz,
                edge_vectors=self._edge_vecs,
                node_vectors=self._node_vecs,
                edge_ids=_np.asarray([it.id for it in edges], dtype=object),
                node_ids=_np.asarray([it.id for it in nodes], dtype=object),
            )
            os.replace(tmp_npz, self.vector_file)
            tmp_meta = self.meta_file.with_suffix(".tmp.json")
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_meta, self.meta_file)
            return {
                "ok": True,
                "graph_path": str(self.graph_path),
                "vector_file": str(self.vector_file),
                "meta_file": str(self.meta_file),
                "model": model,
                "dim": dim,
                "stats": meta["stats"],
                "seconds": round(time.time() - t0, 2),
            }

    def ensure(self, *, build_if_missing: bool = True) -> dict:
        """确保内存索引已加载；若磁盘 DB 不存在/过期则构建。"""
        with self._lock:
            if self._edge_vecs is not None and self._node_vecs is not None:
                return self.stats()
            if self.vector_file.exists() and self.meta_file.exists():
                old_e, old_n, e_map, n_map, old_meta = self._load_existing()
                try:
                    current_hash = _graph_hash(self.graph_path)
                except Exception:  # noqa: BLE001
                    current_hash = ""
                current_model = str(getattr(getattr(self.nlp, "services", None), "settings", None).embed_model
                                    if getattr(getattr(self.nlp, "services", None), "settings", None) is not None else "unknown")
                if (old_meta and old_meta.get("graph_hash") == current_hash
                        and old_meta.get("model") == current_model):
                    self._edge_items = old_e
                    self._node_items = old_n
                    self._edge_index = {it.id: i for i, it in enumerate(old_e)}
                    self._node_index = {it.id: i for i, it in enumerate(old_n)}
                    self._edge_vecs = _np.asarray([e_map[it.id] for it in old_e], dtype="float32") if old_e else _np.zeros((0, 0), dtype="float32")
                    self._node_vecs = _np.asarray([n_map[it.id] for it in old_n], dtype="float32") if old_n else _np.zeros((0, 0), dtype="float32")
                    self._meta = old_meta
                    return self.stats()
            if build_if_missing:
                return self.build(force=False, progress=True)
            raise FileNotFoundError(f"向量库不存在：{self.vector_file}；请先运行 python main.py 向量库 build")

    # ------------------------------ 检索 ------------------------------
    def _vectors(self) -> tuple[Any, Any]:
        if self._edge_vecs is None or self._node_vecs is None:
            self.ensure()
        return self._edge_vecs, self._node_vecs

    def _search_vectors(self, query_vec: list[float], vectors: Any, items: list[条目], top_k: int) -> list[dict]:
        if not items or vectors is None or len(vectors) == 0:
            return []
        q = _np.asarray(query_vec, dtype="float32")
        qn = float(_np.linalg.norm(q)) or 1.0
        norms = _np.linalg.norm(vectors, axis=1)
        scores = (vectors @ q) / _np.maximum(norms * qn, 1e-9)
        k = min(int(top_k), len(items))
        idxs = _np.argsort(-scores)[:k]
        out: list[dict] = []
        for idx in idxs:
            i = int(idx)
            it = items[i]
            out.append({
                "kind": it.kind,
                "id": it.id,
                "score": float(scores[i]),
                "text": it.text,
                "metadata": it.metadata,
            })
        return out

    def search_edges(self, query: str | None = None, *, query_vector: list[float] | None = None,
                     top_k: int = 10) -> list[dict]:
        qv = query_vector if query_vector is not None else self.nlp.embed_one(str(query or ""))
        self._vectors()
        return self._search_vectors(qv, self._edge_vecs, self._edge_items, top_k)

    def search_nodes(self, query: str | None = None, *, query_vector: list[float] | None = None,
                     top_k: int = 10) -> list[dict]:
        qv = query_vector if query_vector is not None else self.nlp.embed_one(str(query or ""))
        self._vectors()
        return self._search_vectors(qv, self._node_vecs, self._node_items, top_k)

    def search(self, query: str, *, top_k: int = 10, kinds: str = "all") -> list[dict]:
        qv = self.nlp.embed_one(str(query or ""))
        out: list[dict] = []
        if kinds in {"all", "edge", "超边"}:
            out.extend(self.search_edges(query_vector=qv, top_k=top_k))
        if kinds in {"all", "node", "节点"}:
            out.extend(self.search_nodes(query_vector=qv, top_k=top_k))
        out.sort(key=lambda x: -float(x.get("score") or 0.0))
        return out[:top_k]

    def stats(self) -> dict:
        if self._edge_vecs is None or self._node_vecs is None:
            if self.vector_file.exists() and self.meta_file.exists():
                self.ensure()
            else:
                return {"ok": False, "exists": False, "vector_file": str(self.vector_file), "meta_file": str(self.meta_file)}
        return {
            "ok": True,
            "exists": True,
            "version": DB_VERSION,
            "graph_path": self._meta.get("graph_path", str(self.graph_path)),
            "vector_file": str(self.vector_file),
            "meta_file": str(self.meta_file),
            "model": self._meta.get("model", ""),
            "dim": self._meta.get("dim", 0),
            "edges": len(self._edge_items),
            "nodes": len(self._node_items),
            "stats": self._meta.get("stats", {}),
            "built_at": self._meta.get("built_at", ""),
            "file_mb": round(self.vector_file.stat().st_size / 1024 / 1024, 2) if self.vector_file.exists() else 0.0,
        }

    def close(self) -> None:
        if isinstance(self.nlp, _仅嵌入服务):
            self.nlp.close()


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python main.py 向量库", description="VDH 超图向量数据库：超边 + 变量节点")
    sub = ap.add_subparsers(dest="cmd")
    for name, help_text in [
        ("build", "构建/增量更新向量库"),
        ("status", "查看向量库状态"),
        ("search", "用本地 Embedding 检索超边/节点"),
    ]:
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--graph", default=None, help="超图 JSON 路径，默认 data/超图_智能体.json")
        sp.add_argument("--db-dir", default=None, help="向量库目录，默认 data/向量库")
        if name == "build":
            sp.add_argument("--force", action="store_true", help="忽略已有缓存重新嵌入")
            sp.add_argument("--no-seed", action="store_true", help="不尝试复用历史规则向量缓存")
        if name == "search":
            sp.add_argument("--query", required=True)
            sp.add_argument("--kind", choices=["all", "edge", "node"], default="all")
            sp.add_argument("--top-k", type=int, default=8)
    args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 1
    graph = Path(args.graph) if args.graph else config.GRAPH_AGENT_JSON
    db_dir = Path(args.db_dir) if args.db_dir else (config.DATA_DIR / "向量库")
    db = 超图向量库(graph, db_dir=db_dir, use_seed=not getattr(args, "no_seed", False))
    try:
        if args.cmd == "build":
            out = db.build(force=bool(getattr(args, "force", False)), progress=True)
            print(json.dumps(out, ensure_ascii=False, indent=2))
        elif args.cmd == "status":
            print(json.dumps(db.stats(), ensure_ascii=False, indent=2))
        else:
            hits = db.search(args.query, top_k=args.top_k, kinds=args.kind)
            print(json.dumps({"query": args.query, "count": len(hits), "results": hits}, ensure_ascii=False, indent=2))
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
