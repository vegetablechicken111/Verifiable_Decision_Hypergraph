# -*- coding: utf-8 -*-
"""项目总入口：只负责把命令行参数交给 ``hgx.cli.main``。

推荐在命令行运行（Windows PowerShell / cmd 均可）：

    python main.py doctor                      # 检查本地大模型接口和指南文件
    python main.py parse                       # 指南 Markdown -> 结构化推荐
    python main.py extract --book AF           # 只抽第一本书：房颤指南（tqdm + 断点续传）
    python main.py extract --workers 4         # 推荐表格 -> 超边（全部指南，有磁盘缓存）
    python main.py extract --source deep --chunk-mode tree   # 按章节树切块 + 全局校验
    python main.py extract --source all --chunk-mode tree    # 表格 + 树切块/审计，覆盖整本指南
    python main.py extract --retry-errors --chunk-mode tree  # 只重跑上次仍有推荐没抽出来的批次
    python main.py build --chunk-mode tree                    # 超边 -> 最终超图（确定性后处理）
    python main.py build --postprocess none                   # 对照：不做语义后处理
    python main.py build --postprocess nlp                    # NLP 后处理（embedding/rerank/decision）
    python main.py verify                                      # 检查四条不变量并做反事实审计
    python main.py edit-eval                                    # 逐条评判后处理编辑
    python main.py judge-eval run                               # 三图对照（LLM 裁判）
    python main.py export                      # 生成 Neo4j 导入文件、HTML 和报告
    python main.py upload --dry-run            # 检查 Neo4j 连接和待导入数量
    python main.py upload                      # 自动导入 Neo4j
    python main.py export --upload             # 生成后立即自动导入
    python main.py hgdb --draw                 # 导入 Hypergraph-DB（原生超边）并可视化
    python main.py patient-template            # 生成患者事实 JSON 模板
    python main.py run --explain oac_recommended  # 对示例患者做正向链推理并解释结论
    python main.py status                      # 查看各阶段产物和缓存数量
    python main.py all --upload                # 完整流程并自动上传
    python 产物备份.py --label baseline         # 把本轮产物归档到 产物备份/，便于对比
    python 产物备份.py --diff A B              # 对比两次备份的关键指标

重要说明：

1. ``extract`` 有三层保护：``data/cache/`` 是单次回答缓存；``data/checkpoints/`` 是批次级断点；批次内还会“整批 -> 二分 -> 单条”降级重试，坏 JSON 不会再让 8 条推荐一起掉进 fallback。
2. ``extract --book AF`` 只抽一本书；完整抽完后会合并回 ``data/hyperedges.json``，保留其他指南。带 ``--limit`` 的调试抽取会单独存文件，不污染正式结果。
3. ``build`` 现在按四阶段走：局部抽取的规则 -> 全局上下文补全（``hgx/contextualize.py``）-> 跨块融合与实体对齐（``hgx/fusion.py``）-> 全局一致性校验（``hgx/validate.py``）。默认只做零成本的确定性部分，``--fuse-llm`` 才调用模型；``--postprocess nlp`` 用本地三件套完成同一批后处理，结果写 ``data/hypergraph.nlppost.json``。
4. ``export`` 默认只写本地文件；加 ``--upload`` 才会通过 Bolt 自动写 Neo4j。密码从 ``NEO4J_PASSWORD`` 环境变量或 ``.env`` 读取，不要写进源码。
5. ``tests/test_core.py`` 是内存单元测试，不写任何数据库；运行它不会在 Neo4j 中产生记录。
"""
import sys
from pathlib import Path

# 保证从任意工作目录启动时，都能找到项目内的 hgx 包。
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hgx.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
