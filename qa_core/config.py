"""制度合规与安全作业RAG系统演示 独立配置模块。

制度合规与安全作业RAG系统演示 是可单独拷贝运行的独立项目：
  - 读取 compliance-safety-rag-demo/.env，其次兼容上一层 .env，最后读取系统环境变量
  - 读取 compliance-safety-rag-demo/scenarios/enterprise_knowledge/scenario.toml
  - 使用 compliance-safety-rag-demo/config/rules.toml 管理查询变体规则
  - 包名保持 qa_core，方便和完整项目代码结构对照
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
ENV_FILES = (PROJECT_ROOT / ".env", REPO_ROOT / ".env")

DEFAULT_TENANT_ID = "default"
DEFAULT_DATASET_ID = "default"
DEFAULT_VISIBILITY = "public"
DEFAULT_USER_ROLE = "public"


def parse_env_file(path: Path) -> dict[str, str]:
    """读取简单 dotenv 文件。"""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


@lru_cache(maxsize=1)
def file_env() -> dict[str, str]:
    """返回 制度合规与安全作业RAG系统演示 读取到的 dotenv 配置。"""
    values: dict[str, str] = {}
    for path in reversed(ENV_FILES):
        values.update(parse_env_file(path))
    return values


def loaded_env_files() -> list[str]:
    """返回实际存在的 dotenv 文件。"""
    return [str(path) for path in ENV_FILES if path.exists()]


def env(name: str, default: str) -> str:
    """按 compliance-safety-rag-demo/.env、上一层 .env、系统环境变量、默认值的顺序取配置。"""
    value = file_env().get(name)
    if value not in (None, ""):
        return value
    value = os.getenv(name)
    return value if value not in (None, "") else default


def env_any(names: tuple[str, ...], default: str = "") -> str:
    """从多个变量名中读取第一个非空值。"""
    values = file_env()
    for name in names:
        value = values.get(name)
        if value not in (None, ""):
            return value
    for name in names:
        value = os.getenv(name)
        if value not in (None, ""):
            return value
    return default


def project_path(value: str) -> Path:
    """把相对路径解析到 compliance-safety-rag-demo 根目录；不存在时兼容上一层仓库根目录。"""
    path = Path(value)
    if path.is_absolute():
        return path
    local_path = PROJECT_ROOT / path
    if local_path.exists():
        return local_path
    return REPO_ROOT / path


@dataclass(frozen=True)
class ScenarioConfig:
    """制度合规与安全作业RAG系统演示 的企业知识库场景配置。"""

    scenario_id: str
    display_name: str
    assistant_name: str
    business_domain: str
    support_contact: str
    faq_collection: str
    doc_collection: str
    valid_sources: tuple[str, ...]
    source_labels: dict[str, str]
    source_patterns: dict[str, str]
    data_root: Path
    faq_csv_path: Path


@dataclass(frozen=True)
class Settings:
    """制度合规与安全作业RAG系统演示 独立运行配置。"""

    scenario_id: str = "enterprise_knowledge"
    milvus_uri: str = "http://localhost:19530"
    mysql_host: str = "127.0.0.1"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: str = "root123"
    mysql_database: str = "subjects_kg"
    embedding_model_path: Path = PROJECT_ROOT / "models" / "bge-m3"
    reranker_model_path: Path = PROJECT_ROOT / "models" / "bge-reranker-large"
    llm_model: str = "qwen-plus"
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_timeout: float = 60.0
    llm_temperature: float = 0.1
    embedding_model_version: str = "bge-m3-local-v1"
    reranker_model_version: str = "bge-reranker-large-local-v1"
    chunk_schema_version: str = "parent_child_v1"
    tenant_id: str = DEFAULT_TENANT_ID
    dataset_id: str = DEFAULT_DATASET_ID
    visibility: str = DEFAULT_VISIBILITY
    allowed_role: str = DEFAULT_USER_ROLE
    rerank_enabled: bool = True
    use_query_variants: bool = True
    retrieval_variant_max: int = 2
    faq_top_k: int = 20
    doc_top_k: int = 20
    rerank_top_n: int = 8
    final_context_top_n: int = 5
    faq_direct_threshold: float = 0.84
    min_context_score: float = 0.2
    max_context_chars: int = 5000

    @property
    def mysql_url(self) -> str:
        return (
            f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}?charset=utf8mb4"
        )

    @property
    def chat_model(self) -> str:
        return self.llm_model

    @property
    def openai_api_key(self) -> str:
        return self.llm_api_key

    @property
    def openai_base_url(self) -> str | None:
        return self.llm_base_url

    @property
    def llm_timeout_seconds(self) -> float:
        return self.llm_timeout


def load_scenario() -> ScenarioConfig:
    """读取 制度合规与安全作业RAG系统演示 自带的 enterprise_knowledge 场景。"""
    scenario_path = PROJECT_ROOT / "scenarios" / "enterprise_knowledge" / "scenario.toml"
    payload = tomllib.loads(scenario_path.read_text(encoding="utf-8"))
    scenario_root = scenario_path.parent
    return ScenarioConfig(
        scenario_id=str(payload["scenario_id"]),
        display_name=str(payload["display_name"]),
        assistant_name=str(payload["assistant_name"]),
        business_domain=str(payload["business_domain"]),
        support_contact=str(payload["support_contact"]),
        faq_collection=str(payload["faq_collection"]),
        doc_collection=str(payload["doc_collection"]),
        valid_sources=tuple(str(item) for item in payload["valid_sources"]),
        source_labels=dict(payload["source_labels"]),
        source_patterns=dict(payload["source_patterns"]),
        data_root=scenario_root / "data",
        faq_csv_path=scenario_root / "faq.csv",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回 制度合规与安全作业RAG系统演示 独立 Settings。"""
    return Settings(
        scenario_id=env("ACTIVE_SCENARIO_ID", "enterprise_knowledge"),
        milvus_uri=env("MILVUS_URI", "http://localhost:19530"),
        mysql_host=env("MYSQL_HOST", "127.0.0.1"),
        mysql_port=int(env("MYSQL_PORT", "3306")),
        mysql_user=env("MYSQL_USER", "root"),
        mysql_password=env("MYSQL_PASSWORD", "root123"),
        mysql_database=env("MYSQL_DATABASE", "subjects_kg"),
        embedding_model_path=project_path(env("EMBEDDING_MODEL_PATH", "models/bge-m3")),
        reranker_model_path=project_path(env("RERANKER_MODEL_PATH", "models/bge-reranker-large")),
        llm_model=env("LLM_MODEL", "qwen-plus"),
        llm_api_key=env_any(("DASHSCOPE_API_KEY", "OPENAI_API_KEY"), ""),
        llm_base_url=env_any(("DASHSCOPE_BASE_URL", "OPENAI_BASE_URL"), "") or None,
        llm_timeout=float(env("LLM_TIMEOUT", "60")),
        llm_temperature=float(env("LLM_TEMPERATURE", "0.1")),
        embedding_model_version=env("EMBEDDING_MODEL_VERSION", "bge-m3-local-v1"),
        reranker_model_version=env("RERANKER_MODEL_VERSION", "bge-reranker-large-local-v1"),
        chunk_schema_version=env("CHUNK_SCHEMA_VERSION", "parent_child_v1"),
        retrieval_variant_max=int(env("RETRIEVAL_VARIANT_MAX", "2")),
        faq_top_k=int(env("FAQ_TOP_K", "20")),
        doc_top_k=int(env("DOC_TOP_K", "20")),
        rerank_top_n=int(env("RERANK_TOP_N", "8")),
        final_context_top_n=int(env("FINAL_CONTEXT_TOP_N", "5")),
        faq_direct_threshold=float(env("FAQ_DIRECT_SCORE_THRESHOLD", "0.84")),
        min_context_score=float(env("RAG_MIN_SCORE_THRESHOLD", "0.2")),
        max_context_chars=int(env("MAX_PROMPT_CONTEXT_CHARS", "5000")),
    )


SCENARIO = load_scenario()

