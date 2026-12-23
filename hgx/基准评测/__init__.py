# -*- coding: utf-8 -*-
"""200 道合成疑难题的统一推理/评测代码包。

目录说明：
* ``模型.py``：讯飞 MaaS spark 客户端（low / budget 4000 / 限流）＋ Unsloth 裁判（关闭 Reasoning）；
* ``公共.py``：统一输出 schema、系统名称、指南工作区路由、JSON/JSONL 与 tqdm 辅助；
* ``我们的VDH.py`` / ``CPGPrompt适配.py`` / ``NICE2ASP适配.py`` /
  ``GraphRAG适配.py`` / ``LightRAG适配.py`` / ``HyperGraphRAG适配.py`` /
  ``NaiveRAG适配.py``：七个对照对象的独立推理适配器；
* ``推理入口.py``：批量推理主入口，每个系统带 tqdm 进度条、断点续跑；
* ``评测入口.py``：统一 LLM Judge 与五项指标报告入口。

入口命令见 ``python main.py 基准推理 --help`` 与 ``python main.py 基准评测 --help``。
"""
