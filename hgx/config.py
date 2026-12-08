# -*- coding: utf-8 -*-
"""统一管理项目路径、环境变量和产物目录。

所有路径都从项目根目录 ``ROOT`` 推导，因此从 PyCharm、从项目根目录运行
``python main.py``，或者从其他工作目录调用本模块，得到的文件位置都一致。

相关命令：

    python main.py doctor          # 检查 .env 中的大模型地址和模型名
    python main.py status          # 查看本模块定义的产物是否存在
    python main.py upload --dry-run  # 检查 Neo4j 连接和待导入数量

Neo4j 地址/账号从环境变量或 ``.env`` 读取；密码没有默认值，也不会写进源码。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PARSED_DIR = ROOT / "parsed_guidelines"
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
# 抽取批次级断点；和 LLM 缓存分开，缓存是“单次回答”，这里是“哪些批次已完成”。
CHECKPOINT_DIR = DATA_DIR / "checkpoints"
OUT_DIR = ROOT / "out"

RECOMMENDATIONS_JSON = DATA_DIR / "recommendations.json"
VARIABLES_JSON = DATA_DIR / "variables.json"
HYPEREDGES_JSON = DATA_DIR / "hyperedges.json"
# 两路（JSON 块级局部 + Markdown 章节全局）抽取的结果，和表格推荐结果分开存
DEEP_HYPEREDGES_JSON = DATA_DIR / "hyperedges_deep.json"
LOCAL_UNITS_JSON = DATA_DIR / "local_units.json"
GLOBAL_UNITS_JSON = DATA_DIR / "global_units.json"
GRAPH_JSON = DATA_DIR / "hypergraph.json"

# --------------------------------------------------------------------------- #
# 切分方式（按文档树对齐）
# --------------------------------------------------------------------------- #
# CHUNK_MODE:
#   legacy = 按字数合并（今天是这个，行为逐字节不变）
#   tree   = 先建章节树，只在节/小节边界切（见 hgx/tree.py / hgx/chunk.py）
CHUNK_MODE = os.getenv("HGX_CHUNK_MODE", "legacy")

# CHUNK_SOURCE（只在 tree 模式下有意义）：
#   auto     = 同名文档优先用 MinerU JSON（有页码、有块类型），缺失时用 Markdown
#   json     = 只用 JSON
#   markdown = 只用 Markdown（验证「只有 md 也能切」这条路径）
CHUNK_SOURCE = os.getenv("HGX_CHUNK_SOURCE", "auto")

# SECTION_SOURCE:
#   legacy = section 字段复刻旧行为（落块前最后一个标题），保证 A/B 只差切分
#   tree   = section 用真实章标题（下游 contextualize/fusion/Neo4j 的分组会变）
SECTION_SOURCE = os.getenv("HGX_SECTION_SOURCE", "legacy")

# 章尾不足 3 个单元的小组是否并进同一章的上一组（默认关闭，避免影响基线）。
MERGE_TINY_GROUPS = os.getenv("HGX_MERGE_TINY", "0") == "1"

# 树模式的产物全部用 _tree 后缀，绝不覆盖旧文件。
LOCAL_UNITS_TREE_JSON = DATA_DIR / "local_units_tree.json"
GLOBAL_UNITS_TREE_JSON = DATA_DIR / "global_units_tree.json"
DEEP_HYPEREDGES_TREE_JSON = DATA_DIR / "hyperedges_deep_tree.json"
GLOBAL_WINDOWS_TREE_JSON = DATA_DIR / "global_windows_tree.json"


def apply_chunk_mode(mode: str | None = None) -> str:
    """把「切分模式」这一个开关同步到所有下游路径。

    这是必须集中处理的一件事：抽取端把 tree 模式的结果写到
    ``hyperedges_deep_tree.json``，如果 build 端仍读 ``hyperedges_deep.json``，
    就会出现「抽完了但 build 完全看不到新规则」的断路。

    调用点：
    * 本模块导入时调一次 → ``HGX_CHUNK_MODE=tree python main.py build`` 也生效；
    * ``extract --chunk-mode tree`` → 同进程内立刻切换；
    * ``build --chunk-mode tree`` → 独立进程单独跑 build 时切换；
    * ``all --chunk-mode tree`` → args 同时传给 extract 和 build。
    """
    global CHUNK_MODE, DEEP_HYPEREDGES_JSON
    chosen = (mode or CHUNK_MODE or "legacy").lower()
    if chosen not in {"legacy", "tree"}:
        chosen = "legacy"
    CHUNK_MODE = chosen
    DEEP_HYPEREDGES_JSON = (
        DEEP_HYPEREDGES_TREE_JSON if chosen == "tree"
        else DATA_DIR / "hyperedges_deep.json"
    )
    return chosen


apply_chunk_mode()

INVARIANTS_JSON = OUT_DIR / "invariants.json"
REPORT_MD = OUT_DIR / "report.md"
NEO4J_DIR = OUT_DIR / "neo4j"
HTML_PATH = OUT_DIR / "hypergraph.html"
# Hypergraph-DB 的原生超图文件；变量是顶点、规则是超边
HGDB_PATH = OUT_DIR / "hypergraph.hgdb"
# 可视化前端资源（g6 / hypergraph-viz / css）的本地缓存，避免依赖 CDN
HGDB_ASSET_DIR = OUT_DIR / "hgdb_assets"

DEFAULT_ENV = {
    "local_api_base": "http://127.0.0.1:8888/v1",
    "local_api_key": "",
    "local_api_model": "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_XL",
    # Neo4j 只给无敏感信息的默认值；NEO4J_PASSWORD 必须由环境或 .env 提供。
    "neo4j_uri": "bolt://127.0.0.1:7687",
    "neo4j_user": "neo4j",
    "neo4j_database": "neo4j",
}


def load_env(path: Path | None = None, override: bool = False) -> dict[str, str]:
    """读取项目根目录下的 ``.env``，返回其中的 ``KEY=VALUE`` 配置。

    规则如下：

    * 空行、``#`` 开头的注释行、不含等号的行都会被忽略；
    * 值两侧的单引号或双引号会被去掉；
    * 默认不覆盖已经存在的系统环境变量，只有 ``override=True`` 才覆盖；
    * 如果 ``.env`` 和系统环境变量都没有某个键，就使用 ``DEFAULT_ENV`` 的默认值。

    当前默认值指向本机 OpenAI 兼容接口 ``http://127.0.0.1:8888/v1``。
    """
    path = path or (ROOT / ".env")
    values: dict[str, str] = {}
    if path.exists():
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
                if override or key not in os.environ:
                    os.environ[key] = val
    for key, default in DEFAULT_ENV.items():
        values.setdefault(key, os.environ.get(key, default))
    return values


def neo4j_settings() -> dict[str, str]:
    """返回 Neo4j 连接配置，兼容大小写环境变量和 ``.env``。

    密码查找顺序：``NEO4J_PASSWORD`` > ``neo4j_password`` > 空字符串。
    空字符串意味着没有配置，上传命令会明确报错，而不是用默认密码尝试。
    """
    env = load_env()
    password = (
        os.environ.get("NEO4J_PASSWORD")
        or env.get("neo4j_password")
        or ""
    )
    return {
        "uri": (
            os.environ.get("NEO4J_URI")
            or env.get("neo4j_uri")
            or os.environ.get("neo4j_uri")
            or DEFAULT_ENV["neo4j_uri"]
        ),
        "user": (
            os.environ.get("NEO4J_USER")
            or env.get("neo4j_user")
            or os.environ.get("neo4j_user")
            or DEFAULT_ENV["neo4j_user"]
        ),
        "password": password,
        "database": (
            os.environ.get("NEO4J_DATABASE")
            or env.get("neo4j_database")
            or os.environ.get("neo4j_database")
            or DEFAULT_ENV["neo4j_database"]
        ),
    }


def ensure_dirs() -> None:
    for d in (DATA_DIR, CACHE_DIR, CHECKPOINT_DIR, OUT_DIR, NEO4J_DIR):
        d.mkdir(parents=True, exist_ok=True)


def guideline_files() -> list[Path]:
    """All MinerU markdown files, one per guideline document."""
    if not PARSED_DIR.exists():
        return []
    return sorted(PARSED_DIR.glob("*/MinerU_markdown_*.md"))


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)
