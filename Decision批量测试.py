# pip install ollama typesafe-sdk
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import ollama
from typesafe_sdk import TypeSafeClient

DATA = r"D:\validation.jsonl"
OLLAMA_MODEL = "nimble-v3"
UNSLOTH_BASE_URL = "http://127.0.0.1:8888"

# unsloth 决策模型服务（复用同一个客户端，httpx 连接池线程安全）
_unsloth_client = TypeSafeClient(base_url=UNSLOTH_BASE_URL, api_key="not-needed")


def load_records(path, limit=None):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            question = json.loads(obj["question"])
            records.append((obj["id"], obj["state"], question, obj.get("label")))
    if limit:
        records = records[:limit]
    return records


def call_ollama(state, question):
    r = ollama.systemone(model=OLLAMA_MODEL, state=state, questions={"answer": question})
    return r.answers["answer"].choice


def call_unsloth(state, question):
    r = _unsloth_client.system_one(state=state, questions={"answer": question})
    return r.choices["answer"].choice


CALLERS = {"ollama": call_ollama, "unsloth": call_unsloth}


def run_sequential(backend, records):
    fn = CALLERS[backend]
    correct = 0
    start = time.perf_counter()
    for _, state, question, label in records:
        pred = fn(state, question)
        if pred == label:
            correct += 1
    total = time.perf_counter() - start
    n = len(records)
    return {
        "total": total,
        "avg": total / n,
        "throughput": n / total,
        "accuracy": correct / n,
    }


def run_workers(backend, records, workers):
    fn = CALLERS[backend]

    def work(rec):
        _, state, question, label = rec
        pred = fn(state, question)
        return pred == label

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(work, records))
    total = time.perf_counter() - start
    n = len(records)
    return {
        "total": total,
        "throughput": n / total,
        "accuracy": sum(results) / n,
    }


def fmt(r):
    return f"总耗时 {r['total']:.2f}s | 吞吐 {r['throughput']:.2f} 条/s | 准确率 {r['accuracy']*100:.2f}%"


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    records = load_records(DATA, limit)
    print(f"记录数: {len(records)}")

    # # 1. 串行基线：谁更快
    # print("\n=== 1. 串行基线（单条逐个请求）===")
    # solo = {}
    # for backend in ("ollama", "unsloth"):
    #     r = run_sequential(backend, records)
    #     solo[backend] = r
    #     print(f"[{backend:8s}] {fmt(r)}  平均每条 {r['avg']*1000:.1f} ms")

    # 2. 单模型并发：各自开 workers 个并发请求
    print(f"\n=== 2. 单模型并发（各 {workers} 并发）===")
    r=run_workers("unsloth", records, workers)
    print(f"[unsloth ] {fmt(r)}")
    # for backend in ("ollama", "unsloth"):
    #     r = run_workers(backend, records, workers)
    #     print(f"[{backend:8s}] {fmt(r)}")

    # # 3. 双模型同时并发：看是否互相拖慢
    # print(f"\n=== 3. 双模型同时并发（各 {workers} 并发，同时跑）===")
    # start = time.perf_counter()
    # with ThreadPoolExecutor(max_workers=2) as ex:
    #     f1 = ex.submit(run_workers, "ollama", records, workers)
    #     f2 = ex.submit(run_workers, "unsloth", records, workers)
    #     r_ollama = f1.result()
    #     r_unsloth = f2.result()
    # wall = time.perf_counter() - start
    # print(f"[ollama  ] {fmt(r_ollama)}")
    # print(f"[unsloth ] {fmt(r_unsloth)}")
    # print(f"两者并行墙钟时间: {wall:.2f}s")
    # print(f"ollama 并行吞吐/串行吞吐 = {r_ollama['throughput']/solo['ollama']['throughput']:.2f}x")
    # print(f"unsloth 并行吞吐/串行吞吐 = {r_unsloth['throughput']/solo['unsloth']['throughput']:.2f}x")
    #

if __name__ == "__main__":
    main()