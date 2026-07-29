"""制度合规与安全作业RAG系统演示 单元测试 — 无需启动 Milvus 或 MySQL 即可运行的快速验证。

测试覆盖：
  1. 场景配置完整性 — 验证 enterprise_knowledge 场景数据真实存在
  2. 业务文件验证 — 确认三个来源各自有数据文件
  3. FAQ 加载完整性 — 验证 FAQ 文档的元数据字段齐全、数据隔离正确
  4. 版本 ID 格式 — 确认版本 ID 与企业级项目约定一致
  5. 检索过滤表达式 — 验证 Milvus 过滤条件包含全部数据边界
  6. 查询变体和追问检测 — 验证改写逻辑的规则匹配

运行方式：
  cd compliance-safety-rag-demo
  python -m pytest tests/test_qa_core.py -v

注意：这些测试只验证纯函数逻辑，不依赖 Milvus / MySQL 的运行时连接。
"""

from __future__ import annotations

import sys
from pathlib import Path


# 将 compliance-safety-rag-demo 根目录加入 Python 搜索路径
MINI_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MINI_ROOT))

from qa_core.config import SCENARIO
from qa_core.ingest import load_faq_documents
from qa_core.kb_version import new_kb_version
from qa_core.loaders import iter_source_files
from qa_core.query import generate_variants, needs_rewrite
from qa_core.retrieval import build_filter_expr


def test_scenario_uses_real_enterprise_data() -> None:
    """验证场景配置指向真实的 enterprise_knowledge 数据。

    检查要点：
      - scenario_id 为 "enterprise_knowledge"
      - FAQ CSV 文件存在
      - 数据根目录存在
      - valid_sources 包含 compliance / operations / security 三个来源
    """
    assert SCENARIO.scenario_id == "enterprise_knowledge"
    assert SCENARIO.faq_csv_path.exists()
    assert SCENARIO.data_root.exists()
    assert set(SCENARIO.valid_sources) == {"compliance", "operations", "security"}


def test_source_files_are_real_business_files() -> None:
    """验证每个数据来源目录下都有实际的业务文件。

    三个来源（compliance / operations / security）各自至少有一个文档文件。
    如果此项失败，请检查 scenarios/enterprise_knowledge/data/{source}_data/ 目录。
    """
    counts = {source: len(iter_source_files(SCENARIO.data_root, source)) for source in SCENARIO.valid_sources}
    assert counts["compliance"] > 0, "compliance 来源目录无文件"
    assert counts["operations"] > 0, "operations 来源目录无文件"
    assert counts["security"] > 0, "security 来源目录无文件"


def test_faq_documents_include_answers_and_versions() -> None:
    """验证 FAQ 加载函数生成的文档包含所有必要元数据。

    检查要点：
      - 文档列表非空
      - 文档数和 ID 数一致
      - kb_version 被正确写入
      - answer 字段存在（用于 FAQ 直出）
      - 数据隔离字段正确（tenant_id / dataset_id / visibility / allowed_roles）
      - 模型版本字段存在（embedding_model_version / chunk_schema_version）
    """
    docs, ids = load_faq_documents("test_version")
    assert docs, "FAQ CSV 无有效数据行"
    assert len(docs) == len(ids), "文档数和 ID 数不一致"
    assert docs[0].metadata["kb_version"] == "test_version"
    assert docs[0].metadata["answer"], "FAQ 文档缺少 answer 字段"
    assert docs[0].metadata["tenant_id"] == "default"
    assert docs[0].metadata["dataset_id"] == "default"
    assert docs[0].metadata["visibility"] == "public"
    assert docs[0].metadata["allowed_roles"] == ["public"]
    assert docs[0].metadata["embedding_model_version"]
    assert docs[0].metadata["chunk_schema_version"]


def test_kb_version_id_matches_full_project_shape() -> None:
    """验证版本 ID 格式与企业级项目约定一致。

    版本 ID 应符合：kb_{scenario_id}_{timestamp}_{hash} 格式。
    例如：kb_enterprise_knowledge_20250618_143052_a1b2c3d4

    注意：ID 不能以 "mini_" 开头（这会导致与企业级版本命名不兼容）。
    """
    version = new_kb_version()
    assert version.startswith("kb_enterprise_knowledge_")
    assert not version.startswith("mini_"), "版本 ID 不应包含 mini_ 前缀"


def test_retrieval_filter_keeps_data_scope_boundary() -> None:
    """验证 Milvus 检索过滤表达式包含完整的数据隔离边界。

    检查过滤条件中包含：
      - kb_version: 版本过滤
      - tenant_id: 租户隔离
      - dataset_id: 数据集隔离
      - visibility: 可见性过滤（public 始终可查）
      - allowed_roles: 角色数组过滤（Milvus array_contains 语法）
      - source: 来源过滤（默认查全部三个来源）
    """
    expr = build_filter_expr(source_filter=None, kb_version="kb_test")
    assert 'kb_version == "kb_test"' in expr
    assert 'tenant_id == "default"' in expr
    assert 'dataset_id == "default"' in expr
    assert '(visibility == "public")' in expr
    assert 'array_contains(allowed_roles, "public")' in expr
    assert 'source in ["compliance", "operations", "security"]' in expr


def test_query_variants_and_followup_detection() -> None:
    """验证查询变体生成和追问检测的逻辑正确性。

    测试场景：
      1. 有历史 + 短追问 + 包含追问问关键词 → needs_rewrite 返回 True
      2. 包含 "流程" 的查询 → 生成包含 "步骤" 的变体
      3. 变体数量受 制度合规与安全作业RAG系统演示 RETRIEVAL_VARIANT_MAX 约束
    """
    # 追问检测：短追问 + 有关键词 → 需要改写
    assert needs_rewrite("那审批呢", ["动火作业票需要哪些审批"])

    # 变体生成读取 compliance-safety-rag-demo/config/rules.toml：流程 → SOP / 处理步骤 / 办理流程
    variants = generate_variants("作业票流程是什么")
    assert variants[0] == "作业票流程是什么"  # 原始查询始终保留
    assert "作业票SOP是什么" in variants
    assert len(variants) <= 3  # 制度合规与安全作业RAG系统演示 默认 RETRIEVAL_VARIANT_MAX=2，即原问题 + 2 个额外变体





