"""真实 Milvus 混合检索封装 — Dense + BM25 Sparse + CrossEncoder Reranker。

这是 制度合规与安全作业RAG系统演示 检索层的核心，通过 langchain_milvus 的 Milvus 类封装：
  1. Dense 向量检索  — BGE-M3 Embedding 生成的 1024 维稠密向量
  2. Sparse BM25 检索 — Milvus 服务端内置的中文 BM25 分词 + 稀疏向量
  3. CrossEncoder 重排 — BGE Reranker Large 对合并结果精排

混合检索流程：
  用户查询
    → Dense Embedding（BGE-M3）
    → Milvus Hybrid Search（Dense + BM25 Sparse 双路）
    → 多查询变体去重合并
    → CrossEncoder Reranker 精排
    → 返回 top_n 结果

集合划分：
  - FAQ 集合：企业常见问题标准答案
  - Doc 集合：业务文档切分后的文本块
"""

from __future__ import annotations

import time
from typing import Literal

from langchain_core.documents import Document

from qa_core.config import SCENARIO, get_settings
from qa_core.models import get_embeddings, get_reranker
from qa_core.schemas import RetrievalHit, RetrievalResult


def escape_expr_value(value: str) -> str:
    """对 Milvus 布尔表达式中的字符串值进行转义。

    Milvus 表达式使用双引号包裹字符串，因此需要对值中的反斜杠和双引号转义。
    例如：value = 'abc"def' → 'abc\\"def'
    """
    return value.replace("\\", "\\\\").replace('"', '\\"')


def bm25_function():
    """创建 Milvus 服务端 BM25 稀疏向量生成函数。

    BM25BuiltInFunction 是 langchain_milvus 提供的便捷封装，
    在 Milvus 服务端自动完成：
      - 中文分词（analyzer_params type=chinese）
      - BM25 分值计算
      - 稀疏向量存储（sparse 字段）

    enable_match=True: 启用 BM25 的 match 搜索（基于词匹配的文本检索）。
    """
    from langchain_milvus import BM25BuiltInFunction

    return BM25BuiltInFunction(
        input_field_names="text",       # 输入：Milvus 中存储原始文本的字段
        output_field_names="sparse",    # 输出：Milvus 中存储稀疏向量的字段
        analyzer_params={"type": "chinese"},  # 使用中文分词器
        enable_match=True,              # 启用基于词匹配的搜索
    )


def connection_args(alias: str) -> dict[str, str]:
    """构建 LangChain Milvus 连接参数。

    alias 用于区分同一进程内连接不同 Milvus 集合的连接别名。
    """
    return {"uri": get_settings().milvus_uri, "alias": alias}


def drop_collection(collection_name: str) -> None:
    """删除指定的 Milvus 集合（仅在集合存在时）。

    用于重建知识库时的清理操作（rebuild --reset-collections）。
    """
    from pymilvus import MilvusClient

    client = MilvusClient(uri=get_settings().milvus_uri)
    if client.has_collection(collection_name):
        client.drop_collection(collection_name)


def build_filter_expr(*, source_filter: str | None, kb_version: str) -> str:
    """构建 制度合规与安全作业RAG系统演示 的 Milvus 标量过滤表达式。

    过滤条件（AND 连接）：
      1. kb_version 过滤 — 只返回指定版本的知识库数据
      2. tenant_id / dataset_id — 数据隔离（当前 Demo 固定为 "default"）
      3. visibility — 可见性过滤（public 或 public + internal/private）
      4. allowed_roles — 角色数组过滤（Milvus array_contains 语法）
      5. source 过滤 — 按数据来源筛选（如只查 "compliance" 来源）
         如果传入 source_filter，只查该来源
         如果未传入，查所有 valid_sources

    示例输出（未指定 source_filter）：
      kb_version == "kb_xxx" and tenant_id == "default" and dataset_id == "default"
      and (visibility == "public") and (array_contains(allowed_roles, "public"))
      and source in ["compliance", "operations", "security"]

    Milvus 表达式语法参考：
      https://milvus.io/docs/boolean.md
    """
    settings = get_settings()

    # 可见性过滤：public 始终可见，internal/private 对匹配的角色可见
    allowed_visibility = ["public"]
    if settings.visibility in {"internal", "private"}:
        allowed_visibility.append(settings.visibility)
    visibility_expr = " or ".join(f'visibility == "{escape_expr_value(item)}"' for item in allowed_visibility)

    # 基本过滤条件
    parts = [
        f'kb_version == "{escape_expr_value(kb_version)}"',
        f'tenant_id == "{escape_expr_value(settings.tenant_id)}"',
        f'dataset_id == "{escape_expr_value(settings.dataset_id)}"',
        f"({visibility_expr})",
        f'(array_contains(allowed_roles, "{escape_expr_value(settings.allowed_role)}"))',
    ]

    # 来源过滤
    if source_filter:
        if source_filter not in SCENARIO.valid_sources:
            raise ValueError(f"Invalid source_filter: {source_filter}")
        parts.append(f'source == "{escape_expr_value(source_filter)}"')
    else:
        allowed = ", ".join(f'"{escape_expr_value(source)}"' for source in SCENARIO.valid_sources)
        parts.append(f"source in [{allowed}]")

    return " and ".join(parts)


def normalize_queries(queries: list[str]) -> list[str]:
    """清洗查询变体列表：去除空白项和重复项，保持原有顺序。"""
    result: list[str] = []
    for query in queries:
        cleaned = str(query or "").strip()
        if cleaned and cleaned not in result:
            result.append(cleaned)
    return result


def document_key(document: Document) -> str:
    """生成文档的去重键。

    优先使用 chunk_id 或 faq_id（唯一且稳定），
    回退到 page_content 前 120 字符（作为备选去重标识）。
    """
    metadata = document.metadata or {}
    return str(metadata.get("chunk_id") or metadata.get("faq_id") or document.page_content[:120])


def rerank(query: str, hits: list[RetrievalHit], top_n: int) -> list[RetrievalHit]:
    """使用 CrossEncoder Reranker 对检索结果精排。

    工作原理：
      1. 构建 (query, document_content) 对
      2. CrossEncoder 对每对进行联合编码并打分
      3. 按分数降序排列，取 top_n 条

    CrossEncoder 相比 Bi-Encoder（Dense Retrieval）的优势：
      - 联合编码能捕获 query-document 之间的细粒度语义交互
      - 但计算量更大，适合在粗召回（Dense/BM25）之后做精排

    输入 hits 应为初步检索结果（通常 20-50 条），
    精排后只保留最相关的 top_n 条（如 8 条）。
    """
    if not hits:
        return []
    # 构建 query-document 对
    pairs = [(query, hit.document.page_content) for hit in hits]
    # CrossEncoder 批量打分
    scores = get_reranker().predict(pairs)
    # 按分数降序排列
    reranked = [
        RetrievalHit(document=hit.document, score=float(score))
        for hit, score in sorted(zip(hits, scores), key=lambda item: float(item[1]), reverse=True)
    ]
    return reranked[:top_n]


class ComplianceMilvusStore:
    """制度合规与安全作业RAG系统演示 的 Milvus 向量存储封装。

    每个实例对应一个 Milvus 集合（FAQ 集合 或 Doc 集合），
    内部通过 langchain_milvus.Milvus 连接 Milvus 服务。

    特性：
      - 懒加载：store 属性首次访问时才创建连接
      - 双向量字段：Dense（BGE-M3）+ Sparse（BM25）
      - Dynamic Field 启用：可灵活扩展标量过滤字段
      - Session 一致性级别：写入立即可读

    主要方法：
      - add_documents(): 写入文档
      - search_many():   多查询变体混合检索 + 去重 + Reranker 精排
    """

    def __init__(self, collection_name: str) -> None:
        """初始化存储封装。

        Args:
            collection_name: Milvus 集合名称
        """
        self.collection_name = collection_name
        self._store = None  # 懒加载：首次访问 store 属性时才创建

    @property
    def store(self):
        """懒加载创建 LangChain Milvus 向量存储实例。

        配置说明：
          - embedding_function: BGE-M3 Dense Embedding
          - builtin_function:   服务端 BM25 稀疏向量生成
          - vector_field: ["dense", "sparse"] — 双向量字段
          - text_field: "text" — 存储原始文本的字段
          - primary_field: "pk" — 主键字段
          - auto_id=False: 使用自定义 ID（便于去重和追溯）
          - enable_dynamic_field=True: 允许动态添加标量字段（如 source、kb_version 等）
          - consistency_level="Session": 会话级一致性（写入立即可见）
          - drop_old=False: 不自动删除已有集合
        """
        from langchain_milvus import Milvus

        if self._store is None:
            self._store = Milvus(
                embedding_function=get_embeddings(),
                builtin_function=bm25_function(),
                collection_name=self.collection_name,
                connection_args=connection_args(f"compliance_demo_{self.collection_name}"),
                vector_field=["dense", "sparse"],
                text_field="text",
                primary_field="pk",
                auto_id=False,
                enable_dynamic_field=True,
                consistency_level="Session",
                drop_old=False,
            )
        return self._store

    def add_documents(self, documents: list[Document], ids: list[str]) -> list[str]:
        """将文档写入 Milvus 集合。

        每个文档会同时：
          1. BGE-M3 编码 → dense 向量
          2. Milvus 服务端 BM25 编码 → sparse 向量
          3. 标量字段存入动态字段（metadata 中的 key-value）

        Args:
            documents: LangChain Document 列表
            ids: 对应的唯一 ID 列表（长度必须与 documents 一致）

        Returns:
            写入的 ID 列表
        """
        if not documents:
            return []
        return self.store.add_documents(documents=documents, ids=ids)

    def search_many(
        self,
        queries: list[str],
        *,
        k: int,
        source_filter: str | None,
        kb_version: str,
        source_type: Literal["faq", "doc"],
        rerank_hits: bool = True,
    ) -> RetrievalResult:
        """多查询变体混合检索 — 核心检索入口。

        检索流程：
          1. 清洗查询变体列表（去空白、去重）
          2. 构建 Milvus 标量过滤表达式
          3. 对每个查询变体执行混合检索（Dense + BM25）
          4. 合并去重（相同文档保留最高分）
          5. 可选：CrossEncoder Reranker 精排
          6. 返回 RetrievalResult（含命中列表、耗时等）

        Args:
            queries:      查询变体列表
            k:            每个变体检索的 top_k 数量
            source_filter: 来源筛选或 None
            kb_version:   知识库版本标识
            source_type:  来源类型标识（"faq" 或 "doc"）
            rerank_hits:  是否启用 CrossEncoder 精排

        Returns:
            RetrievalResult（命中列表、最高分、耗时等）
        """
        started = time.perf_counter()
        # 第一步：清洗查询变体
        searched_queries = normalize_queries(queries)
        # 第二步：构建过滤表达式
        expr = build_filter_expr(source_filter=source_filter, kb_version=kb_version)
        merged: dict[str, RetrievalHit] = {}

        # 第三步：逐个查询变体检索 + 合并去重
        for query in searched_queries:
            docs_with_scores = self.store.similarity_search_with_score(
                query=query,
                k=k,
                expr=expr,
            )
            for document, score in docs_with_scores:
                hit = RetrievalHit(document=document, score=float(score))
                key = document_key(document)
                previous = merged.get(key)
                # 去重逻辑：同一个文档多次命中，保留最高分
                if previous is None or hit.score > previous.score:
                    merged[key] = hit

        # 第四步：按分数降序排列
        hits = sorted(merged.values(), key=lambda item: item.score, reverse=True)

        # 第五步：CrossEncoder Reranker 精排
        if rerank_hits and hits:
            hits = rerank(searched_queries[0], hits, get_settings().rerank_top_n)

        # 计算总耗时（毫秒）
        elapsed_ms = (time.perf_counter() - started) * 1000
        return RetrievalResult(
            source_type=source_type,
            query=searched_queries[0] if searched_queries else "",
            hits=hits,
            elapsed_ms=elapsed_ms,
        )


def faq_store() -> ComplianceMilvusStore:
    """FAQ 集合的 Milvus 存储实例。

    FAQ 集合存储企业常见问题及其标准答案，
    检索命中高置信度时可直接返回答案，不走 LLM 生成。
    """
    return ComplianceMilvusStore(SCENARIO.faq_collection)


def doc_store() -> ComplianceMilvusStore:
    """文档集合的 Milvus 存储实例。

    文档集合存储业务文档切分后的文本块（chunk），
    检索结果作为 LLM 生成答案的参考上下文。
    """
    return ComplianceMilvusStore(SCENARIO.doc_collection)


