# -*- coding: utf-8 -*-
"""项目总入口：只负责把命令行参数交给 ``hgx.cli.main``。

推荐在命令行运行（Windows PowerShell / cmd 均可）：

    python main.py doctor                      # 检查本地大模型接口和指南文件
    python main.py parse                       # 指南 Markdown -> 结构化推荐
    python main.py extract --book AF           # 只抽第一本书：房颤指南（tqdm + 断点续传）
    python main.py extract --workers 4         # 推荐 -> 超边（全部指南，有磁盘缓存）
    python main.py build                       # 超边 -> 最终超图、依赖图、强连通分量
    python main.py verify                      # 检查四条不变量并做反事实审计
    python main.py export                      # 生成 Neo4j 导入文件、HTML 和报告
    python main.py upload --dry-run            # 检查 Neo4j 连接和待导入数量
    python main.py upload                      # 自动导入 Neo4j
    python main.py export --upload             # 生成后立即自动导入
    python main.py patient-template            # 生成患者事实 JSON 模板
    python main.py run --explain oac_recommended  # 对示例患者做正向链推理并解释结论
    python main.py status                      # 查看各阶段产物和缓存数量
    python main.py all --upload                # 完整流程并自动上传

重要说明：

1. ``extract`` 现在有两层保护：``data/cache/`` 是单次大模型回答缓存；``data/checkpoints/`` 是批次级断点，每完成一批就落盘，Ctrl+C 后用同一条命令重跑会跳过已完成批次。
2. ``extract --book AF`` 只抽一本书；完整抽完后会合并回 ``data/hyperedges.json``，保留其他指南。带 ``--limit`` 的调试抽取会单独存文件，不污染正式结果。
3. ``export`` 默认只写本地文件；加 ``--upload`` 才会通过 Bolt 自动写 Neo4j。密码从 ``NEO4J_PASSWORD`` 环境变量或 ``.env`` 读取，不要写进源码。
4. ``tests/test_core.py`` 是内存单元测试，不写任何数据库；运行它不会在 Neo4j 中产生记录。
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
