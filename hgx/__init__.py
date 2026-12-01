# -*- coding: utf-8 -*-
"""``hgx`` 包：把临床指南编译成可验证的决策超图。

包内模块按流水线阶段拆分：解析（parse_guidelines）、抽取（extract）、
组装（build）、验证（verify）、推理（engine）、导出（export_neo4j）、
可视化（viz）和报告（report）。

统一入口是项目根目录下的 ``main.py``：

    python main.py --help
"""

__version__ = "0.1.0"
