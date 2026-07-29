"""MySQL 知识库版本管理 — 与完整项目对齐的建表和版本控制。

制度合规与安全作业RAG系统演示 直接使用完整项目的表结构和版本生成逻辑，确保：
  - 版本 ID 格式一致（kb_{scenario_id}_{timestamp}_{config_hash}）
  - 表结构兼容（完整项目可以读取 制度合规与安全作业RAG系统演示 创建的版本记录）
  - 版本状态流转一致（STAGED → ACTIVE → 归档）

两张核心表：
  kb_versions        — 版本详情的 append-only 记录表
  kb_active_versions — 每个场景当前激活版本的指针表

版本状态机：
  STAGED（创建时）→ ACTIVE（激活后）→ 上一条 ACTIVE 降为 STAGED
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from qa_core.config import SCENARIO, get_settings


# === 数据库表常量 ===

KB_VERSIONS_TABLE = "kb_versions"     # 版本详情表
KB_ACTIVE_TABLE = "kb_active_versions" # 当前激活版本的指针表
STATUS_STAGED = "STAGED"              # 已创建但未激活
STATUS_ACTIVE = "ACTIVE"             # 已激活（当前在线）


# === 时间戳工具 ===

def utc_now() -> str:
    """返回 ISO 格式的当前 UTC 时间戳。

    用于写入 kb_versions.created_at / activated_at 字段。
    """
    return datetime.now(timezone.utc).isoformat()


def utc_file_stamp() -> str:
    """返回版本 ID 中使用的时间戳格式（YYYYMMDD_HHMMSS）。

    用于生成可读的版本标识，例如：
      kb_enterprise_knowledge_20250618_143052_a1b2c3d4
    """
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


# === 序列化工具 ===

def json_dumps(value: Any) -> str:
    """将元数据序列化为 JSON 字符串，格式与完整项目一致。

    使用 ensure_ascii=False 保留中文字符（可读性更好），
    sort_keys=True 保证输出确定性。
    """
    return json.dumps(value or {}, ensure_ascii=False, sort_keys=True)


def stable_hash(*parts: object) -> str:
    """从版本定义参数生成稳定的 SHA256 哈希。

    用于版本 ID 中嵌入配置指纹，确保不同配置产生不同版本标识。
    输入：场景 ID、模型版本、集合名称等。
    输出：64 位十六进制哈希字符串。
    """
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# === 数据类 ===

@dataclass(frozen=True)
class KBVersion:
    """知识库版本记录 — 使用完整项目的表结构。

    虽然 制度合规与安全作业RAG系统演示 不直接使用这个数据类进行查询（而是使用原始 SQL），
    但它明确了版本记录的结构，方便理解和调试。

    Attributes:
        scenario_id:             场景标识
        kb_version:              版本 ID
        description:             版本描述
        status:                  状态（STAGED / ACTIVE / ARCHIVED）
        created_at:              创建时间
        activated_at:            激活时间
        doc_collection:          Milvus 文档集合名
        faq_collection:          Milvus FAQ 集合名
        embedding_model_version: Embedding 模型版本
        reranker_model_version:  Reranker 模型版本
        chunk_schema_version:   切分策略版本
    """

    scenario_id: str
    kb_version: str
    description: str
    status: str
    created_at: str
    activated_at: str | None
    doc_collection: str
    faq_collection: str
    embedding_model_version: str
    reranker_model_version: str
    chunk_schema_version: str


# === 版本 ID 生成 ===

def new_kb_version() -> str:
    """生成与完整项目完全兼容的知识库版本 ID。

    格式：kb_{scenario_id}_{timestamp}_{config_hash_8chars}

    其中 config_hash 由以下参数决定：
      - scenario_id
      - embedding_model_version
      - reranker_model_version
      - chunk_schema_version
      - doc_collection / faq_collection

    这样当任何配置参数变化时，会自动产生不同的版本 ID。
    取 hash 前 8 位作为后缀，兼顾唯一性和可读性。

    示例输出：
      kb_enterprise_knowledge_20250618_143052_a1b2c3d4
    """
    settings = get_settings()
    config_hash = stable_hash(
        SCENARIO.scenario_id,
        settings.embedding_model_version,
        settings.reranker_model_version,
        settings.chunk_schema_version,
        SCENARIO.doc_collection,
        SCENARIO.faq_collection,
    )[:8]
    return f"kb_{SCENARIO.scenario_id}_{utc_file_stamp()}_{config_hash}"


# === 数据库连接 ===

def get_engine() -> Engine:
    """创建 MySQL SQLAlchemy 引擎。

    使用 pool_pre_ping=True：每次从连接池取出连接时先测试连通性，
    防止因 MySQL 服务端超时断开而导致的 "MySQL server has gone away" 错误。
    """
    return create_engine(get_settings().mysql_url, pool_pre_ping=True)


# === 建表 ===

def init_tables(engine: Engine | None = None) -> None:
    """创建知识库版本管理所需的两张 MySQL 表。

    使用 CREATE TABLE IF NOT EXISTS 确保幂等（多次调用不会报错）。

    表结构：
      kb_versions:
        - 组合主键 (scenario_id, kb_version)
        - 索引：scenario_id + status（查询活跃版本）
        - 索引：scenario_id + created_at（按时间排序）
        - 字段与完整项目一致，包含 created_by、sources_json、stats_json
          （制度合规与安全作业RAG系统演示 中这些字段值较简单，但保留以保持兼容性）

      kb_active_versions:
        - 主键 scenario_id（每个场景只有一个激活版本）
        - active_kb_version: 当前激活的版本 ID
        - previous_kb_version: 上一激活版本 ID（用于回滚）
    """
    engine = engine or get_engine()
    with engine.begin() as conn:
        # 版本详情表
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS kb_versions (
                    scenario_id VARCHAR(128) NOT NULL,
                    kb_version VARCHAR(191) NOT NULL,
                    status VARCHAR(32) NOT NULL,
                    description TEXT NULL,
                    created_at VARCHAR(40) NOT NULL,
                    activated_at VARCHAR(40) NULL,
                    archived_at VARCHAR(40) NULL,
                    doc_collection VARCHAR(191) NOT NULL,
                    faq_collection VARCHAR(191) NOT NULL,
                    embedding_model_version VARCHAR(191) NOT NULL,
                    reranker_model_version VARCHAR(191) NOT NULL,
                    chunk_schema_version VARCHAR(191) NOT NULL,
                    created_by VARCHAR(128) NOT NULL,
                    sources_json LONGTEXT NULL,
                    stats_json LONGTEXT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    PRIMARY KEY (scenario_id, kb_version),
                    INDEX idx_kb_versions_status (scenario_id, status),
                    INDEX idx_kb_versions_created_at (scenario_id, created_at)
                ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
                """
            )
        )
        # 激活版本指针表
        conn.execute(
            text(
                """
                CREATE TABLE IF NOT EXISTS kb_active_versions (
                    scenario_id VARCHAR(128) PRIMARY KEY,
                    active_kb_version VARCHAR(191) NOT NULL DEFAULT '',
                    previous_kb_version VARCHAR(191) NOT NULL DEFAULT '',
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
                ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
                """
            )
        )


# === 版本管理操作 ===

def create_version(description: str = "compliance safety rebuild", *, engine: Engine | None = None) -> str:
    """在 MySQL 中创建一个知识库版本记录（状态：STAGED）。

    操作步骤：
      1. 确保表已创建（init_tables 幂等）
      2. 生成新版本 ID
      3. 插入 kb_versions 记录（status=STAGED）
      4. 将场景的 valid_sources 和创建原因记录到 sources_json / stats_json

    Args:
        description: 版本描述（默认为 "compliance safety rebuild"）

    Returns:
        新创建的版本 ID
    """
    engine = engine or get_engine()
    init_tables(engine)
    settings = get_settings()
    version = new_kb_version()

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO kb_versions
                    (
                        scenario_id, kb_version, status, description, created_at,
                        activated_at, archived_at, doc_collection, faq_collection,
                        embedding_model_version, reranker_model_version, chunk_schema_version,
                        created_by, sources_json, stats_json
                    )
                VALUES
                    (
                        :scenario_id, :kb_version, :status, :description, :created_at,
                        NULL, NULL, :doc_collection, :faq_collection,
                        :embedding_model_version, :reranker_model_version, :chunk_schema_version,
                        :created_by, :sources_json, :stats_json
                    )
                """
            ),
            {
                "scenario_id": SCENARIO.scenario_id,
                "kb_version": version,
                "status": STATUS_STAGED,
                "description": description,
                "created_at": utc_now(),
                "doc_collection": SCENARIO.doc_collection,
                "faq_collection": SCENARIO.faq_collection,
                "embedding_model_version": settings.embedding_model_version,
                "reranker_model_version": settings.reranker_model_version,
                "chunk_schema_version": settings.chunk_schema_version,
                "created_by": "gzbdemo",
                "sources_json": json_dumps(list(SCENARIO.valid_sources)),
                "stats_json": json_dumps({"created_reason": "gzbdemo_rebuild"}),
            },
        )

    return version


def activate_version(kb_version: str, *, engine: Engine | None = None) -> None:
    """将指定版本标记为当前激活版本。

    操作步骤（在事务中执行，保证原子性）：
      1. 获取当前激活版本指针（FOR UPDATE 行锁防止并发冲突）
      2. 将之前所有 ACTIVE 版本降级为 STAGED
      3. 将目标版本升级为 ACTIVE
      4. Upsert kb_active_versions 指针表（插入或更新）

    设计要点：
      - 使用 SELECT ... FOR UPDATE 加行锁防止并发激活冲突
      - 同时保留 previous_kb_version 用于版本回滚
      - 整个激活流程在同一个事务中（engine.begin()），中间失败自动回滚

    Args:
        kb_version: 要激活的版本 ID
    """
    engine = engine or get_engine()
    init_tables(engine)
    now = utc_now()

    with engine.begin() as conn:
        # 获取当前激活版本指针（加行锁防并发）
        pointer = conn.execute(
            text(
                """
                SELECT active_kb_version, previous_kb_version
                FROM kb_active_versions
                WHERE scenario_id = :scenario_id
                FOR UPDATE
                """
            ),
            {"scenario_id": SCENARIO.scenario_id},
        ).mappings().first()

        # 记录上一版本（用于回滚）
        previous = str(pointer["active_kb_version"] or "") if pointer else ""
        # 如果目标版本已经是激活版本，使用记录的 previous 值
        if previous == kb_version and pointer:
            previous = str(pointer["previous_kb_version"] or "")

        # 将所有当前 ACTIVE 版本降级为 STAGED
        conn.execute(
            text(
                """
                UPDATE kb_versions
                SET status = :staged_status
                WHERE scenario_id = :scenario_id AND status = :active_status
                """
            ),
            {
                "scenario_id": SCENARIO.scenario_id,
                "staged_status": STATUS_STAGED,
                "active_status": STATUS_ACTIVE,
            },
        )

        # 将目标版本升级为 ACTIVE
        conn.execute(
            text(
                """
                UPDATE kb_versions
                SET status = :active_status, activated_at = :activated_at
                WHERE scenario_id = :scenario_id AND kb_version = :kb_version
                """
            ),
            {
                "scenario_id": SCENARIO.scenario_id,
                "kb_version": kb_version,
                "active_status": STATUS_ACTIVE,
                "activated_at": now,
            },
        )

        # 更新激活版本指针（INSERT ON DUPLICATE KEY UPDATE）
        conn.execute(
            text(
                """
                INSERT INTO kb_active_versions
                    (scenario_id, active_kb_version, previous_kb_version)
                VALUES
                    (:scenario_id, :active_kb_version, :previous_kb_version)
                ON DUPLICATE KEY UPDATE
                    active_kb_version = VALUES(active_kb_version),
                    previous_kb_version = VALUES(previous_kb_version),
                    updated_at = CURRENT_TIMESTAMP
                """
            ),
            {
                "scenario_id": SCENARIO.scenario_id,
                "active_kb_version": kb_version,
                "previous_kb_version": previous,
            },
        )


def active_version(*, engine: Engine | None = None) -> str:
    """查询当前场景的激活版本 ID。

    如果尚不存在激活版本（首次启动未重建），抛出 RuntimeError 并提示
    用户运行 rebuild 脚本。

    Args:
        engine: 可选的 SQLAlchemy 引擎（用于依赖注入 / 测试）

    Returns:
        当前激活的版本 ID

    Raises:
        RuntimeError: 尚未有激活版本（需先执行 rebuild）
    """
    engine = engine or get_engine()
    init_tables(engine)

    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                SELECT active_kb_version
                FROM kb_active_versions
                WHERE scenario_id = :scenario_id
                """
            ),
            {"scenario_id": SCENARIO.scenario_id},
        ).mappings().first()

    if not row or not str(row["active_kb_version"] or "").strip():
        raise RuntimeError("No active KB version. Run: python scripts/rebuild.py")

    return str(row["active_kb_version"])



