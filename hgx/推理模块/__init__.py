# -*- coding: utf-8 -*-
"""VDH 推理模块（中文命名包）。

模块分工：
* ``推理大模型.py``：NVIDIA / 远程 Unsloth / 本地 OpenAI-compatible LLM 适配；
* ``向量库.py``：超图超边 + 变量节点的持久化向量数据库（data/向量库）；
* ``推理证据.py``：本地 Embedding/Reranker/Decision 封装 + 规则/证据检索；
* ``光束搜索.py``：Jev/Decision-guided AND-OR Hypergraph Beam Search；
* ``推理控制.py``：事实规范化、三值符号求值、目标补证、决策轨迹与审计；
* ``推理低参与.py``：VDH-Low 主入口（Head LLM → 本地推理 → Tail LLM）；
* ``疑难评测.py``：疑难 QA 指标评测与 LLM 裁判。

命令行入口：
    python main.py vdh-low --self-check
    python main.py 向量库 build
    python main.py 疑难评测 --help
"""
