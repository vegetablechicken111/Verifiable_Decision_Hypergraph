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
INVARIANTS_JSON = OUT_DIR / "invariants.json"
REPORT_MD = OUT_DIR / "report.md"
NEO4J_DIR = OUT_DIR / "neo4j"
HTML_PATH = OUT_DIR / "hypergraph.html"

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
