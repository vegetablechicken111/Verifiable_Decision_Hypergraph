# -*- coding: utf-8 -*-
"""疑难评测题：多系统统一推理入口（每个系统独立 tqdm 进度条、JSONL 断点续跑）。"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .. import 配置 as config
from .公共 import (
    BENCH_OUT_DIR, DATA_PATH, KG_GRAPHRAG, KG_HYPERGRAPHRAG, KG_LIGHTRAG,
    KG_NAIVERAG, NICE_ROOT, CPG_ROOT, SYSTEMS, load_questions, parse_system_list,
    read_jsonl_last, save_json,
)
from .模型 import XunfeiClient, XunfeiSettings, UnslothJudge


def _doctor(args: argparse.Namespace) -> int:
    env = config.load_env()
    checks: dict[str, Any] = {"env": {}, "paths": {}, "imports": {}, "live": None}
    checks["env"] = {
        "xunfei_api_url": bool(env.get("XUNFEI_LLM_API_URL")),
        "xunfei_api_key": bool(env.get("XUNFEI_LLM_API_KEY")),
        "xunfei_model": env.get("XUNFEI_LLM_MODEL"),
        "remote_api_base": env.get("remote_api_base"),
        "remote_model_name": env.get("remote_model_name"),
        "remote_api_key": bool(env.get("remote_api_key")),
        "siliconflow_api_key": bool(env.get("siliconflow_api_key")),
    }
    paths = {
        "dataset": DATA_PATH,
        "cpg_trees": CPG_ROOT / "cardiovascular_decision_trees.json",
        "nice_rules": NICE_ROOT / "output_files" / "CV" / "1" / "rulegen_raw.lp",
        "nice_prompt": NICE_ROOT / "input_files" / "prompt_files" / "K2P" / "extract_facts.txt",
        "graphrag": KG_GRAPHRAG,
        "lightrag": KG_LIGHTRAG,
        "hypergraphrag": KG_HYPERGRAPHRAG,
        "naiverag": KG_NAIVERAG,
    }
    for k, p in paths.items():
        checks["paths"][k] = {"exists": Path(p).exists(), "path": str(p), "is_dir": Path(p).is_dir()}
    for name in ["clingo", "graphrag", "lightrag", "tqdm", "requests"]:
        try:
            __import__(name)
            checks["imports"][name] = True
        except Exception as exc:  # noqa: BLE001
            checks["imports"][name] = f"ERROR: {exc}"[:200]
    if args.doctor_live:
        live: dict[str, Any] = {}
        try:
            client = XunfeiClient()
            t0 = time.time()
            reply = client.chat(
                [{"role": "user", "content": "Reply with the single word OK."}],
                max_tokens=512,
            )
            live["xunfei"] = {"ok": True, "seconds": round(time.time() - t0, 1), "reply": str(reply)[:80]}
        except Exception as exc:  # noqa: BLE001
            live["xunfei"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        try:
            judge = UnslothJudge(use_cache=False)
            t0 = time.time()
            res = judge.judge("是否启动降压药？", "是，SBP≥130 应启动。", "是")
            live["unsloth_judge"] = {"ok": res.get("verdict") != "error", "seconds": round(time.time() - t0, 1), "result": res}
        except Exception as exc:  # noqa: BLE001
            live["unsloth_judge"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
        checks["live"] = live
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0


def _build_adapter(system: str, args: argparse.Namespace, client: Any | None,
                   on_result) -> Any:
    common = {
        "workers": args.workers,
        "use_cache": not args.no_cache,
        "on_result": on_result,
    }
    if system == "vdh":
        from .我们的VDH import VDH_adapter
        return VDH_adapter(
            workers=args.workers, use_cache=not args.no_cache, on_result=on_result,
            max_decision_calls=args.vdh_max_decision_calls,
            provider=args.vdh_provider,
            top_k=args.vdh_top_k,
            evidence_packet_k=args.vdh_evidence_packet_k,
            use_beam=not args.vdh_no_beam,
            beam_width=args.vdh_beam_width,
            beam_depth=args.vdh_beam_depth,
            beam_seed_candidates=args.vdh_beam_seed_candidates,
        )
    if system == "cpgprompt":
        from .CPGPrompt适配 import CPGPrompt适配器
        return CPGPrompt适配器(
            workers=args.workers, client=client, on_result=on_result,
            max_steps=args.cpg_max_steps, rephrase=args.cpg_rephrase,
            max_tokens=args.xunfei_max_tokens,
            translate=not args.cpg_no_translate,
            translate_max_tokens=args.cpg_translate_max_tokens,
        )
    if system == "nice2asp":
        from .NICE2ASP适配 import NICE2ASP适配器
        return NICE2ASP适配器(
            workers=args.workers, client=client, on_result=on_result,
            rules_path=args.nice_rules, max_models=args.nice_max_models,
            fact_max_tokens=args.nice_fact_max_tokens,
            prompt_mode=args.nice_prompt_mode,
            translate=not args.nice_no_translate,
            translate_max_tokens=args.nice_translate_max_tokens,
        )
    if system == "graphrag_local":
        from .GraphRAG适配 import GraphRAG适配器
        return GraphRAG适配器(
            workers=args.workers, client=client, on_result=on_result,
            max_context_chars=args.max_context_chars,
            community_level=args.graphrag_level,
            answer_max_tokens=args.answer_max_tokens,
        )
    if system == "lightrag_local":
        from .LightRAG适配 import LightRAG适配器
        return LightRAG适配器(
            workers=args.workers, client=client, on_result=on_result,
            max_context_chars=args.max_context_chars,
            llm_max_tokens=args.xunfei_max_tokens,
            answer_max_tokens=args.answer_max_tokens,
            rerank_enabled=not args.lightrag_no_rerank,
            rerank_model=args.lightrag_rerank_model,
            rerank_chunk_top_k=args.lightrag_rerank_chunk_top_k,
            rerank_min_score=args.lightrag_min_rerank_score,
            rerank_candidates=args.lightrag_rerank_candidates,
            rerank_doc_chars=args.lightrag_rerank_doc_chars,
            rerank_tpm=args.lightrag_rerank_tpm,
            keyword_mode=args.lightrag_keyword_mode,
        )
    if system == "hypergraphrag":
        from .HyperGraphRAG适配 import HyperGraphRAG适配器
        return HyperGraphRAG适配器(
            workers=args.workers, client=client, on_result=on_result,
            max_context_chars=args.max_context_chars,
            llm_max_tokens=args.xunfei_max_tokens,
            answer_max_tokens=args.answer_max_tokens,
            top_k=args.hypergraphrag_top_k,
        )
    if system == "naive_rag":
        from .NaiveRAG适配 import NaiveRAG适配器
        return NaiveRAG适配器(
            workers=args.workers, client=client, on_result=on_result,
            max_context_chars=args.max_context_chars,
            nr_root=Path(args.naiverag_root) if args.naiverag_root else None,
            answer_max_tokens=args.answer_max_tokens,
            recall_top_k=args.naiverag_recall_top_k,
            rerank_top_k=args.naiverag_rerank_top_k,
            rerank_candidates=args.naiverag_rerank_candidates,
            rerank_doc_chars=args.naiverag_rerank_doc_chars,
            rerank_model=args.naiverag_rerank_model,
            rerank_min_score=args.naiverag_min_rerank_score,
            rerank_tpm=args.naiverag_rerank_tpm,
        )
    if system == "ablation_keyword_symbolic":
        from ..消融实验.关键词符号 import KeywordSymbolicBaseline
        return KeywordSymbolicBaseline(
            workers=args.workers, on_result=on_result,
            top_k=args.ablation_top_k,
        )
    if system == "ablation_decision_only":
        from ..消融实验.Decision推理 import DecisionOnlyBaseline
        return DecisionOnlyBaseline(
            workers=args.workers, on_result=on_result,
            top_k=args.ablation_top_k,
            candidate_options=args.ablation_decision_options,
            use_cache=not args.no_cache,
        )
    if system == "ablation_retrieval_rerank":
        from ..消融实验.检索重排 import RetrievalRerankBaseline
        return RetrievalRerankBaseline(
            workers=args.workers, client=client, on_result=on_result,
            max_context_chars=args.max_context_chars,
            answer_max_tokens=args.answer_max_tokens,
            top_k=args.ablation_top_k,
            use_cache=not args.no_cache,
        )
    if system == "ablation_greedy_decode":
        from ..消融实验.贪婪解码 import GreedyDecodeBaseline
        # 默认与本轮 VDH 使用相同的 Decision 补证预算，保证“只换 Beam -> Greedy”单变量对比
        greedy_calls = (
            args.vdh_max_decision_calls
            if args.ablation_greedy_max_decision_calls is None
            else args.ablation_greedy_max_decision_calls
        )
        return GreedyDecodeBaseline(
            workers=args.workers, on_result=on_result,
            max_decision_calls=greedy_calls,
            provider=args.vdh_provider,
            top_k=args.ablation_top_k,
            evidence_packet_k=args.vdh_evidence_packet_k,
            use_cache=not args.no_cache,
        )
    raise ValueError(f"未知系统：{system}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python main.py 基准推理",
        description="合成疑难 QA：VDH/CPGPrompt/NICE2ASP/GraphRAG-local/LightRAG-local/HyperGraphRAG/NaiveRAG 统一推理",
    )
    ap.add_argument("--input", default=str(DATA_PATH), help="题库 JSON，默认 data/疑难评测pilot_200题.json")
    ap.add_argument("--out-dir", default=str(BENCH_OUT_DIR), help="输出目录，默认 out/基准200")
    ap.add_argument("--systems", default="all",
                    help="all 或逗号分隔：vdh,cpgprompt,nice2asp,graphrag_local,lightrag_local,"
                         "hypergraphrag,naive_rag；消融需显式指定 ablation_keyword_symbolic,"
                         "ablation_decision_only,ablation_retrieval_rerank,ablation_greedy_decode")
    ap.add_argument("--workers", type=int, default=4, help="每个系统的并发题目数（默认 4；讯飞平台上限 20，不可超过）")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（冒烟测试）")
    ap.add_argument("--ids", default=None, help="只跑指定题号，如 HQ-001,HQ-050")
    ap.add_argument("--fresh", action="store_true", help="忽略已有 JSONL 重跑（默认断点续跑；--no-cache 会自动启用）")
    ap.add_argument("--retry-errors", action="store_true", help="断点续跑时重跑已有 error 字段的题")
    ap.add_argument("--no-cache", action="store_true",
                    help="完全重跑：禁用 LLM/NLP 缓存，并自动忽略已有 JSONL（持久向量库仍作为索引读取）")
    ap.add_argument("--xunfei-max-tokens", type=int, default=8192, help="讯飞 spark max_tokens，默认 8192")
    ap.add_argument("--reasoning-effort", default="low", help="讯飞思考强度，默认 low")
    ap.add_argument("--reasoning-budget", type=int, default=4000, help="讯飞 reasoning_budget，默认 4000")
    ap.add_argument("--max-context-chars", type=int, default=24000, help="GraphRAG/LightRAG 上下文最大字符数，默认 24000")
    ap.add_argument("--answer-max-tokens", type=int, default=8192, help="统一回答器 max_tokens，默认 8192")
    ap.add_argument("--cpg-max-steps", type=int, default=80, help="CPGPrompt 单题决策树最大步数，默认 80")
    ap.add_argument("--cpg-rephrase", action="store_true", help="CPGPrompt 按原版额外调用 LLM 重写节点问题（默认关闭以省调用）")
    ap.add_argument("--cpg-no-translate", action="store_true",
                    help="关闭 CPGPrompt 决策树后的 LLM 中文翻译器，复现旧纯叶子文本输出（消融用）")
    ap.add_argument("--cpg-translate-max-tokens", type=int, default=4096,
                    help="CPGPrompt 出口翻译器 max_tokens，默认 4096")
    ap.add_argument("--nice-rules", default=None, help="覆盖 NICE2ASP ASP 规则文件路径")
    ap.add_argument("--nice-fact-max-tokens", type=int, default=16384, help="NICE2ASP 事实抽取 max_tokens，默认 16384（给低思考+事实输出留足空间）")
    ap.add_argument("--nice-max-models", type=int, default=10, help="NICE2ASP clingo 最多 answer sets，默认 10")
    ap.add_argument("--nice-prompt-mode", choices=["compact", "full"], default="compact",
                    help="NICE2ASP 事实抽取提示：compact=裁剪指南规则并给常量词表（推荐，避免长 prompt 卡顿）；full=原版完整规则")
    ap.add_argument("--nice-no-translate", action="store_true",
                    help="关闭 NICE2ASP clingo 后的 LLM 中文翻译器，复现旧纯 ASP 原子输出（消融用）")
    ap.add_argument("--nice-translate-max-tokens", type=int, default=4096,
                    help="NICE2ASP 出口翻译器 max_tokens，默认 4096")
    ap.add_argument("--graphrag-level", type=int, default=2, help="GraphRAG local community_level，默认 2")
    ap.add_argument("--lightrag-no-rerank", action="store_true",
                    help="关闭 LightRAG local 检索后的 BGE Reranker（默认开启）")
    ap.add_argument("--lightrag-rerank-model", default=None,
                    help="LightRAG Reranker 模型，默认读 .env 的 siliconflow_model_name")
    ap.add_argument("--lightrag-rerank-chunk-top-k", type=int, default=20,
                    help="LightRAG Reranker 后保留的 chunk 数，默认 20")
    ap.add_argument("--lightrag-min-rerank-score", type=float, default=0.0,
                    help="LightRAG Reranker 最低分数阈值，默认 0.0（不过滤）")
    ap.add_argument("--lightrag-rerank-candidates", type=int, default=32,
                    help="送入 BGE Reranker 的候选 chunk 数，默认 32（原版召回约 80-100，太多会打爆 TPM）")
    ap.add_argument("--lightrag-rerank-doc-chars", type=int, default=1200,
                    help="Reranker 每篇文档最多字符数，默认 1200（硅基流动 BGE rerank 上下文 8K）")
    ap.add_argument("--lightrag-rerank-tpm", type=int, default=420000,
                    help="本地 rerank TPM 滑动窗口上限，默认 420000（官网 L0 为 500000，留安全余量）")
    ap.add_argument("--lightrag-keyword-mode", choices=["local", "llm"], default="local",
                    help="LightRAG 查询关键词：local=本地术语映射（跳过每题的 LLM 关键词抽取，默认，快约一倍）；llm=LightRAG 官方 LLM 抽关键词（慢）")
    ap.add_argument("--hypergraphrag-top-k", type=int, default=60,
                    help="HyperGraphRAG hybrid 检索 top_k，默认 60（官方默认）")
    ap.add_argument("--naiverag-root", default=str(KG_NAIVERAG),
                    help="Naive RAG 向量库根目录，默认 kg/naiverag")
    ap.add_argument("--naiverag-recall-top-k", type=int, default=32,
                    help="Naive RAG 每本指南 BGE-M3 向量召回数，默认 32")
    ap.add_argument("--naiverag-rerank-top-k", type=int, default=8,
                    help="Naive RAG BGE Reranker 重排后保留 chunk 数，默认 8")
    ap.add_argument("--naiverag-rerank-candidates", type=int, default=32,
                    help="Naive RAG 送入 Reranker 的候选 chunk 总数，默认 32")
    ap.add_argument("--naiverag-rerank-doc-chars", type=int, default=1200,
                    help="Naive RAG 每个候选送入 Reranker 的字符上限，默认 1200")
    ap.add_argument("--naiverag-rerank-model", default=None,
                    help="Naive RAG Reranker 模型，默认读 .env siliconflow_model_name")
    ap.add_argument("--naiverag-min-rerank-score", type=float, default=0.0,
                    help="Naive RAG Reranker 最低分数阈值，默认 0.0")
    ap.add_argument("--naiverag-rerank-tpm", type=int, default=420_000,
                    help="Naive RAG Reranker 本地 TPM 上限，默认 420000")
    ap.add_argument("--ablation-top-k", type=int, default=12,
                    help="消融 Baseline 的检索 top_k，默认 12（与 VDH 保持一致）")
    ap.add_argument("--ablation-decision-options", type=int, default=3,
                    help="消融2（纯 Decision）送给 Decision model 的候选规则数，默认 3")
    ap.add_argument("--ablation-greedy-max-decision-calls", type=int, default=None,
                    help="消融4（Greedy Decode）的 Decision 补证次数上限；默认 None=跟随 --vdh-max-decision-calls")
    ap.add_argument("--vdh-max-decision-calls", type=int, default=4,
                    help="VDH 每题最多本地 Decision 补证次数（补证预算，同时是默认 Beam 深度），默认 4")
    ap.add_argument("--vdh-beam-width", type=int, default=3,
                    help="VDH Beam 宽度 K（每层保留的最高分分支数），默认 3")
    ap.add_argument("--vdh-beam-depth", type=int, default=None,
                    help="VDH Beam 最大补证深度；默认 None=等于 --vdh-max-decision-calls")
    ap.add_argument("--vdh-beam-seed-candidates", type=int, default=None,
                    help="VDH Beam 初始播种候选规则数；默认 None=max(beam_width+2, 4)")
    ap.add_argument("--vdh-no-beam", action="store_true",
                    help="关闭 VDH Beam（退回贪心补证路径；正常对比请用 ablation_greedy_decode）")
    ap.add_argument("--vdh-provider", choices=["xunfei", "unsloth", "nvidia", "local"], default="xunfei",
                    help="VDH Head/Tail LLM provider；默认 xunfei（.env spark-x2.6，控制变量用）")
    ap.add_argument("--vdh-top-k", type=int, default=12, help="VDH 规则检索 top-k，默认 12")
    ap.add_argument("--vdh-evidence-packet-k", type=int, default=8,
                    help="VDH Tail 只读 evidence_packet 再召回条数，默认 8；0 关闭")
    ap.add_argument("--doctor", action="store_true", help="检查环境/路径/依赖后退出")
    ap.add_argument("--doctor-live", action="store_true", help="doctor 时额外真实 ping 讯飞与 Unsloth Judge")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    # 用户说 --no-cache 时，直觉上就是要“完全重跑”，不能只关 LLM 缓存却继续读旧 JSONL。
    if args.no_cache:
        args.fresh = True
        print(
            "[缓存策略] --no-cache 已生效：禁用 LLM/NLP 缓存，并忽略已有 JSONL 从头重跑；"
            "data/向量库 是持久索引而非临时缓存，仍会被读取（如需重建：python main.py 向量库 build --force）。",
            flush=True,
        )

    if args.doctor or args.doctor_live:
        return _doctor(args)

    if args.workers < 1 or args.workers > 20:
        ap.error("--workers 必须在 1..20 之间（讯飞平台并发上限 20；建议先用 4）")
    if args.vdh_max_decision_calls < 0:
        ap.error("--vdh-max-decision-calls 必须 >= 0")
    if args.vdh_beam_width < 1:
        ap.error("--vdh-beam-width 必须 >= 1")
    if args.vdh_beam_depth is not None and args.vdh_beam_depth < 0:
        ap.error("--vdh-beam-depth 必须 >= 0")
    if args.vdh_beam_seed_candidates is not None and args.vdh_beam_seed_candidates < 1:
        ap.error("--vdh-beam-seed-candidates 必须 >= 1")
    if args.ablation_greedy_max_decision_calls is not None and args.ablation_greedy_max_decision_calls < 0:
        ap.error("--ablation-greedy-max-decision-calls 必须 >= 0")
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(args.input, limit=args.limit, ids=args.ids)
    if not questions:
        print(json.dumps({"error": "没有可运行的题目"}, ensure_ascii=False))
        return 1
    systems = parse_system_list(args.systems)
    run_meta_path = out_dir / "运行元信息.json"
    try:
        run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {}
    except Exception:
        run_meta = {}
    run_meta.update({
        "input": str(Path(args.input).resolve()),
        "question_count_total": len(questions),
        "systems_requested": systems,
        "workers": args.workers,
        "xunfei": {
            "reasoning_effort": args.reasoning_effort,
            "reasoning_budget": args.reasoning_budget,
            "max_tokens": args.xunfei_max_tokens,
            "max_concurrency": 20,
            "tpm_limit": 1_000_000,
        },
        "judge_note": "Judge 使用 Unsloth，reasoning_effort=none",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    run_meta.setdefault("systems", {})

    for idx, system in enumerate(systems, 1):
        label = SYSTEMS[system]["label"]
        pred_path = out_dir / f"推理_{system}.jsonl"
        existing = {} if args.fresh else read_jsonl_last(pred_path)
        done_ids = {
            qid for qid, r in existing.items()
            if not (getattr(args, "retry_errors", False) and r.get("error"))
        }
        todo = [q for q in questions if str(q.get("id")) not in done_ids]
        if args.fresh and pred_path.exists():
            pred_path.unlink()
        lock = threading.Lock()
        mode = "完全重跑" if args.fresh else "断点续跑"
        print(
            f"\n=== [{idx}/{len(systems)}] {label}（{system}） [{mode}] "
            f"已完成 {len(questions)-len(todo)}/{len(questions)}，待跑 {len(todo)} ===",
            flush=True,
        )
        if not todo:
            continue
        # 为当前系统创建生成客户端（VDH 及自带头尾 LLM 的基线不需要外部统一回答器客户端）
        client: XunfeiClient | None = None
        if system not in {
            "vdh", "ablation_keyword_symbolic", "ablation_decision_only", "ablation_greedy_decode",
        }:
            client = XunfeiClient(
                settings=XunfeiSettings.from_env(),
                use_cache=not args.no_cache,
                max_tokens=args.xunfei_max_tokens,
                reasoning_effort=args.reasoning_effort,
                reasoning_budget=args.reasoning_budget,
            )
        bar = tqdm(
            total=len(questions), initial=len(questions) - len(todo),
            desc=label, unit="题", dynamic_ncols=True, leave=True,
        )

        def on_result(row: dict) -> None:
            with lock:
                with pred_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                bar.update(1)
                bar.set_postfix_str(
                    f"{row.get('question_id')}: "
                    f"{'EXEC' if row.get('executable') else 'SAFE'}"
                    f"{' ERR' if row.get('error') else ''}"
                )

        adapter = None
        t0 = time.time()
        sys_meta: dict[str, Any] = {
            "system": system,
            "label": label,
            "prediction_file": str(pred_path),
            "questions_in_this_run": len(todo),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        try:
            adapter = _build_adapter(system, args, client, on_result)
            adapter.run(todo)
        except Exception as exc:  # noqa: BLE001
            print(f"[{system}] 运行异常：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            sys_meta["fatal_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                bar.close()
            except Exception:
                pass
            if adapter is not None and hasattr(adapter, "close"):
                try:
                    adapter.close()
                except Exception:
                    pass
            sys_meta["elapsed_seconds"] = round(time.time() - t0, 1)
            sys_meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            if client is not None:
                sys_meta["xunfei_stats"] = client.describe_stats()
            if adapter is not None and hasattr(adapter, "stats"):
                try:
                    sys_meta["adapter_stats"] = adapter.stats()
                except Exception:
                    pass
            run_meta["systems"][system] = sys_meta
            save_json(run_meta_path, run_meta)
            if client is not None:
                st = client.describe_stats()
                print(
                    f"[{system}] 完成：请求={st.get('requests')} "
                    f"缓存命中={st.get('cache_hits')} HTTP={st.get('http_calls')} "
                    f"token_in={st.get('prompt_tokens')} token_out={st.get('completion_tokens')} "
                    f"失败={st.get('failures')} 耗时={sys_meta['elapsed_seconds']}s",
                    flush=True,
                )
    print(f"\n全部完成；输出：{out_dir}", flush=True)
    return 0
