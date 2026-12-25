# -*- coding: utf-8 -*-
"""VDH 推理阶段的消融实验 Baseline。

这里只放推理期基线，不改冻结的规则图 ``data/超图_智能体.json``：
* ``关键词符号.py``：纯关键词检索 + VDH 符号推理，不调用任何神经网络模型；
* ``Decision推理.py``：Embedding 召回 + Reranker + Decision model 选择，不跑符号规则求值；
* ``检索重排.py``：Embedding 召回 + Reranker + 统一回答器，类似 GraphRAG/LightRAG；
* ``贪婪解码.py``：保留 Embedding/Reranker/Decision/符号核心，仅将 Beam Search 换成 Greedy Decoding。

四组都遵守 ``基准评测`` 的统一结果 schema，方便和 VDH-Low 用同一套 Judge 对比。
"""
from __future__ import annotations

from .公共 import ABLATION_SYSTEM_NAMES

__all__ = ["ABLATION_SYSTEM_NAMES"]
