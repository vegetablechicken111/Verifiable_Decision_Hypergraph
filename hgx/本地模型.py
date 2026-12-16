# -*- coding: utf-8 -*-
"""NLP 审计层用到的三个外部服务客户端。

分工是固定的，不能互换：

* **Embedding（本地 Ollama）**：只负责「召回」。把要找的范围从几千个句子缩到几十个。
* **Rerank（SiliconFlow）**：只负责「候选内排序」。它给的是相关性分数，不是概率，
  所以不能拿它的分数当「支持/不支持」的判定。
* **Decision（本地 TypeSafe / System One）**：只负责「极性判定」。输入状态 + 固定选项，
  输出每个选项的概率。没有它就不做语义判定，而不是拿相似度凑一个数。

三个客户端都遵守同一条工程约束：**磁盘缓存 + 失败重试 + 可单独探测**。
审计是只读的，跑一次可能几千次调用；没有缓存会重复烧钱，失败一次也不该让整轮崩掉。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

from . import 配置 as config

# 句子切分：临床指南里大量使用缩写（e.g. / i.e. / vs.），这些点不能当句末。
_ABBREV = {
    "e.g", "i.e", "eg", "ie", "vs", "etc", "dr", "mr", "ms", "no", "fig", "ref",
    "approx", "ca", "cf", "al", "eq", "vs.",
}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def sha(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    n = min(len(a), len(b))
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(x * x for x in a[:n]))
    nb = math.sqrt(sum(x * x for x in b[:n]))
    return dot / (na * nb) if na and nb else 0.0


def split_sentences(text: str, min_len: int = 30, max_len: int = 600) -> list[str]:
    """把一段原文切成句子，去掉标题/短碎片。"""
    out: list[str] = []
    for block in re.split(r"\n+", text or ""):
        block = block.strip()
        if not block:
            continue
        for sent in _SENT_SPLIT.split(block):
            sent = re.sub(r"\s+", " ", sent).strip()
            if not sent or len(sent) < min_len:
                continue
            if len(sent) > max_len:
                sent = sent[:max_len]
            out.append(sent)
    return out


class NlpServiceError(RuntimeError):
    """外部服务不可用或返回不合法数据。"""


@dataclass
class NlpSettings:
    ollama_base: str = "http://localhost:11434"
    embed_model: str = "embeddinggemma-2:740m"
    rerank_provider: str = "siliconflow"   # siliconflow | nvidia | local
    rerank_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    # 本地 sentence-transformers CrossEncoder（GPU），不经过任何 API
    local_rerank_model: str = r"D:\zerank-2-reranker"
    local_rerank_device: str = "cuda:0"
    decision_base: str = "http://127.0.0.1:8888"
    decision_key: str = ""
    timeout: float = 120.0
    retries: int = 3
    retry_sleep: float = 1.5
    cache_dir: Path = field(default_factory=lambda: config.NLP_CACHE_DIR)

    @classmethod
    def from_env(cls) -> "NlpSettings":
        env = config.load_env()
        provider = (env.get("rerank_provider") or "").strip().lower()
        if not provider:
            provider = "nvidia" if env.get("NVIDIA_API_KEY") else "siliconflow"
        if provider == "local":
            rerank_url = ""
            rerank_key = ""
            rerank_model = env.get("local_rerank_model") or r"D:\zerank-2-reranker"
        elif provider == "nvidia":
            rerank_url = env.get("NVIDIA_BASE_URL") or ""
            rerank_key = env.get("NVIDIA_API_KEY") or ""
            rerank_model = env.get("NVIDIA_MODEL") or "nvidia/nemotron-3.5-rerank-1b"
        else:
            rerank_url = env.get("siliconflow_api_base") or "https://api.siliconflow.cn/v1/rerank"
            rerank_key = env.get("siliconflow_api_key") or ""
            rerank_model = env.get("siliconflow_model_name") or "BAAI/bge-reranker-v2-m3"
        return cls(
            rerank_provider=provider,
            ollama_base=env.get("local_ollama_base") or "http://localhost:11434",
            embed_model=env.get("local_ollama_model") or "embeddinggemma-2:740m",
            rerank_url=rerank_url,
            rerank_key=rerank_key,
            rerank_model=rerank_model,
            decision_base=env.get("local_decision_base") or "http://127.0.0.1:8888",
            decision_key=env.get("local_api_key") or "",
            timeout=float(env.get("nlp_timeout") or 120),
        )


class DiskCache:
    """按内容寻址的磁盘缓存。

    和 ``llm.py`` 的缓存分开目录：这里存的是 embedding 向量和判定结果，
    体积和用途都不同，混在一起会让清理变麻烦。
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or config.NLP_CACHE_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str):
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 缓存坏了就当没有
            return None

    def put(self, key: str, payload) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)


class EmbeddingClient:
    def __init__(self, settings: NlpSettings, cache: DiskCache) -> None:
        self.s = settings
        self.cache = cache
        self.calls = 0
        self.cached = 0
        self._reporter = None
        # Ollama 是单模型服务，并发请求只会排队；串行化避免多个线程同时触发加载。
        self._lock = threading.Lock()

    def _event(self, payload: dict) -> None:
        if self._reporter is not None:
            self._reporter({"service": "embedding", **payload})

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        texts = [t or "" for t in texts]
        out: list[list[float] | None] = [None] * len(texts)
        todo: list[int] = []
        hit_texts: list[str] = []
        for i, t in enumerate(texts):
            hit = self.cache.get(sha("embed", self.s.embed_model, t))
            if isinstance(hit, list) and hit:
                out[i] = hit
                self.cached += 1
                hit_texts.append(t[:160])
            else:
                todo.append(i)
        if hit_texts:
            self._event({
                "stage": "cache",
                "model": self.s.embed_model,
                "cached": True,
                "count": len(hit_texts),
                "samples": hit_texts[:3],
            })
        for start in range(0, len(todo), batch_size):
            part = todo[start : start + batch_size]
            # keep_alive 让 Ollama 把模型常驻显存；不加的话空闲 5 分钟就卸载，
            # 下一次请求又要重新加载，表现为“卡住、显存没波动”。
            payload = {"model": self.s.embed_model, "input": [texts[i] for i in part],
                       "keep_alive": "1h"}
            with self._lock:
                data = self._post("/api/embed", payload)
            vecs = data.get("embeddings") or []
            if len(vecs) != len(part):
                raise NlpServiceError(
                    f"embedding 返回数量不匹配：期望 {len(part)}，得到 {len(vecs)}"
                )
            for i, vec in zip(part, vecs):
                out[i] = vec
                self.cache.put(sha("embed", self.s.embed_model, texts[i]), vec)
            self.calls += len(part)
            self._event({
                "stage": "embed",
                "model": self.s.embed_model,
                "count": len(part),
                "dim": len(vecs[0]) if vecs else 0,
                "samples": [t[:160] for t in [texts[i] for i in part][:3]],
            })
        return [v or [] for v in out]

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]

    def _post(self, path: str, payload: dict) -> dict:
        url = self.s.ollama_base.rstrip("/") + path
        last: Exception | None = None
        for attempt in range(self.s.retries):
            try:
                # 本机 Ollama 不能走系统代理：Windows 上 HTTP_PROXY 会把
                # 127.0.0.1:11434 也劫持到代理端口，表现为连接被重置、模型不加载。
                session = requests.Session()
                session.trust_env = False
                r = session.post(url, json=payload, timeout=self.s.timeout)
                r.raise_for_status()
                return r.json()
            except Exception as exc:  # noqa: BLE001 - 统一重试
                last = exc
                time.sleep(self.s.retry_sleep * (attempt + 1))
        raise NlpServiceError(f"embedding 请求失败：{last}")


class RerankClient:
    def __init__(self, settings: NlpSettings, cache: DiskCache) -> None:
        self.s = settings
        self.cache = cache
        self.calls = 0
        self.cached = 0
        self._reporter = None
        self._model = None
        self._lock = threading.Lock()

    def _event(self, payload: dict) -> None:
        if self._reporter is not None:
            self._reporter({"service": "rerank", **payload})

    def _local_scores(self, query: str, documents: list[str]) -> list[float]:
        """本地 CrossEncoder：模型只加载一次，常驻 GPU；predict 加锁串行。"""
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.s.rerank_model,
                                           device=self.s.local_rerank_device)
            pairs = [(query, d) for d in documents]
            scores = self._model.predict(pairs, convert_to_tensor=True)
            return [float(x) for x in scores]

    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[dict]:
        documents = [d or "" for d in documents]
        if not documents:
            return []
        key = sha("rerank", self.s.rerank_provider, self.s.rerank_model, query, *documents)
        hit = self.cache.get(key)
        if isinstance(hit, list):
            self.cached += 1
            self._event({
                "stage": "cache", "model": self.s.rerank_model, "cached": True,
                "query": query[:240], "candidates": len(documents),
                "top": hit[: top_n or len(hit)],
            })
            return hit[: top_n or len(hit)]
        if self.s.rerank_provider == "local":
            scores = self._local_scores(query, documents)
            results = sorted(
                ({"index": i, "score": s} for i, s in enumerate(scores)),
                key=lambda x: -x["score"],
            )
            self.cache.put(key, results)
            self.calls += 1
            self._event({
                "stage": "rerank", "model": self.s.rerank_model,
                "query": query[:240], "candidates": len(documents),
                "top": results[: top_n or len(results)],
            })
            return results[: top_n or len(results)]

        if not self.s.rerank_key:
            raise NlpServiceError("siliconflow_api_key 为空，无法调用 rerank")
        if self.s.rerank_provider == "nvidia":
            body = {
                "model": self.s.rerank_model,
                "query": {"text": query},
                "passages": [{"text": d} for d in documents],
            }
        else:
            body = {
                "model": self.s.rerank_model,
                "query": query,
                "documents": documents,
                "top_n": min(top_n or len(documents), len(documents)),
                "return_documents": False,
            }
        last: Exception | None = None
        for attempt in range(self.s.retries):
            try:
                r = requests.post(
                    self.s.rerank_url,
                    headers={
                        "Authorization": f"Bearer {self.s.rerank_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                    timeout=self.s.timeout,
                )
                r.raise_for_status()
                data = r.json()
                if self.s.rerank_provider == "nvidia":
                    results = [
                        {"index": int(x["index"]), "score": float(x.get("logit", 0.0))}
                        for x in (data.get("rankings") or [])
                    ]
                else:
                    results = [
                        {"index": int(x["index"]), "score": float(x["relevance_score"])}
                        for x in (data.get("results") or [])
                    ]
                results.sort(key=lambda x: -x["score"])
                self.cache.put(key, results)
                self.calls += 1
                self._event({
                    "stage": "rerank", "model": self.s.rerank_model,
                    "query": query[:240], "candidates": len(documents),
                    "documents": [d[:260] for d in documents[:5]],
                    "top": results[: top_n or len(results)],
                })
                return results[: top_n or len(results)]
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(self.s.retry_sleep * (attempt + 1))
        raise NlpServiceError(f"rerank 请求失败：{last}")


class DecisionClient:
    """TypeSafe / System One 决策模型。

    ``Choice`` 返回选项概率分布；这是本层唯一可以拿来设阈值的东西。
    没有可用模型时抛 ``NlpServiceError``，由上层决定是跳过还是中止。
    """

    def __init__(self, settings: NlpSettings, cache: DiskCache) -> None:
        self.s = settings
        self.cache = cache
        self.calls = 0
        self.cached = 0
        self._client = None
        self._reporter = None

    def _event(self, payload: dict) -> None:
        if self._reporter is not None:
            self._reporter({"service": "decision", **payload})

    def _ensure(self):
        if self._client is not None:
            return self._client
        try:
            from typesafe_sdk import TypeSafeClient
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确提示
            raise NlpServiceError(
                "未安装 typesafe_sdk，无法调用决策模型；pip install typesafe-sdk"
            ) from exc
        self._client = TypeSafeClient(
            base_url=self.s.decision_base,
            api_key=self.s.decision_key,
            timeout=self.s.timeout,
        )
        return self._client

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:  # noqa: BLE001
                pass
            self._client = None

    def choose(
        self,
        state: str,
        question: str,
        options: dict[str, str],
        *,
        instructions: str = "",
        cache_key_extra: str = "",
    ) -> dict:
        key = sha(
            "decide", self.s.decision_base, state, question,
            json.dumps(options, ensure_ascii=False, sort_keys=True),
            instructions, cache_key_extra,
        )
        hit = self.cache.get(key)
        if isinstance(hit, dict) and hit.get("label"):
            self.cached += 1
            self._event({
                "stage": "cache", "cached": True,
                "state": state[:1200], "question": question,
                "options": options, "result": hit,
            })
            return hit

        client = self._ensure()
        from typesafe_sdk import Choice

        last: Exception | None = None
        for attempt in range(self.s.retries):
            try:
                text = f"{question}\n{instructions}".strip() if instructions else question
                resp = client.system_one(
                    state=state,
                    questions={
                        "judgement": Choice(
                            instructions=text,
                            criteria=options,
                        )
                    },
                )
                ans = resp.answers["judgement"]
                result = {
                    "label": ans.choice,
                    "confidence": float(ans.confidence),
                    "probabilities": dict(ans.probabilities),
                    "model": getattr(resp, "model", ""),
                }
                self.cache.put(key, result)
                self.calls += 1
                self._event({
                    "stage": "choose", "cached": False,
                    "state": state[:1200], "question": question,
                    "options": options, "result": result,
                })
                return result
            except Exception as exc:  # noqa: BLE001 - 模型加载/超时都重试
                last = exc
                time.sleep(self.s.retry_sleep * (attempt + 1) * 2)
        raise NlpServiceError(f"决策模型调用失败：{last}")

    def score(self, state: str, rubric: list[str], *, instructions: str = "") -> dict:
        key = sha("score", self.s.decision_base, state, json.dumps(rubric, ensure_ascii=False))
        hit = self.cache.get(key)
        if isinstance(hit, dict) and "score" in hit:
            self.cached += 1
            return hit
        client = self._ensure()
        from typesafe_sdk import Score

        last: Exception | None = None
        for attempt in range(self.s.retries):
            try:
                resp = client.system_one(
                    state=state,
                    questions={
                        "judgement": Score(
                            instructions=instructions or "Rate the state.",
                            criteria=rubric,
                        )
                    },
                )
                ans = resp.answers["judgement"]
                result = {
                    "score": float(ans.score),
                    "confidence": float(ans.confidence),
                    "probabilities": dict(ans.probabilities),
                    "model": getattr(resp, "model", ""),
                }
                self.cache.put(key, result)
                self.calls += 1
                return result
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(self.s.retry_sleep * (attempt + 1) * 2)
        raise NlpServiceError(f"决策模型打分失败：{last}")

    def noul(self, state: str, statement: str, *, instructions: str = "") -> float:
        key = sha("noul", self.s.decision_base, state, statement)
        hit = self.cache.get(key)
        if isinstance(hit, dict) and "noul" in hit:
            self.cached += 1
            return float(hit["noul"])
        client = self._ensure()
        from typesafe_sdk import Noul

        last: Exception | None = None
        for attempt in range(self.s.retries):
            try:
                resp = client.system_one(
                    state=state,
                    questions={
                        "judgement": Noul(
                            instructions=instructions or statement,
                            criteria={"statement": statement},
                        )
                    },
                )
                ans = resp.answers["judgement"]
                result = {"noul": float(ans.noul), "model": getattr(resp, "model", "")}
                self.cache.put(key, result)
                self.calls += 1
                return float(ans.noul)
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(self.s.retry_sleep * (attempt + 1) * 2)
        raise NlpServiceError(f"决策模型 Noul 调用失败：{last}")


class NullCache:
    """空缓存：`NLP_DISABLE_CACHE=1` 时使用，强制每次都真实调用。"""

    def get(self, key: str):
        return None

    def put(self, key: str, value) -> None:
        return None


class Services:
    """三个客户端的容器；测试里可以整体替换成假实现。"""

    def __init__(self, settings: NlpSettings | None = None,
                 use_cache: bool = True) -> None:
        self.settings = settings or NlpSettings.from_env()
        import os

        env_off = os.environ.get("NLP_DISABLE_CACHE", "").strip().lower() in {"1", "true", "yes"}
        self.cache = DiskCache(self.settings.cache_dir) if (use_cache and not env_off) else NullCache()
        self.embed = EmbeddingClient(self.settings, self.cache)
        self.rerank = RerankClient(self.settings, self.cache)
        self.decision = DecisionClient(self.settings, self.cache)

    def set_reporter(self, fn) -> None:
        """把同一个事件回调装到三个客户端上，用于 trace / 进度显示。"""
        self.embed._reporter = fn
        self.rerank._reporter = fn
        self.decision._reporter = fn

    def close(self) -> None:
        self.decision.close()

    def health(self, check_decision: bool = True) -> dict:
        out = {"embedding": False, "rerank": False, "decision": False, "errors": {}}
        try:
            v = self.embed.embed_one("health check")
            out["embedding"] = bool(v)
        except Exception as exc:  # noqa: BLE001
            out["errors"]["embedding"] = str(exc)[:200]
        try:
            self.rerank.rerank("health check", ["health check"], top_n=1)
            out["rerank"] = True
        except Exception as exc:  # noqa: BLE001
            out["errors"]["rerank"] = str(exc)[:200]
        if check_decision:
            try:
                self.decision.choose(
                    "This is a health check.",
                    "Is this a health check?",
                    {"yes": "yes", "no": "no"},
                )
                out["decision"] = True
            except Exception as exc:  # noqa: BLE001
                out["errors"]["decision"] = str(exc)[:200]
        return out
