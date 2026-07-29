"""命令行知识库重建脚本 — 将 FAQ 和业务文档加载入库并激活新版本。

使用方式：
  # 增量重建（默认：相同 ID 的文档会更新，不删除旧数据）
  python compliance-safety-rag-demo/scripts/rebuild.py

  # 完全重建（先删除已有 Milvus 集合，再重新创建）
  python compliance-safety-rag-demo/scripts/rebuild.py --reset-collections

  # 自定义版本描述
  python compliance-safety-rag-demo/scripts/rebuild.py --description "更新了动火作业许可制度"

输出：JSON 格式的入库结果（scenario_id、版本号、FAQ 条数、Doc chunk 数）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 将 compliance-safety-rag-demo 根目录加入 Python 搜索路径，确保能够 import qa_core 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qa_core.ingest import rebuild


def main() -> None:
    """CLI 入口 — 解析参数、执行重建、输出 JSON 结果。"""
    parser = argparse.ArgumentParser(description="Rebuild the compliance and safety RAG demo knowledge base.")
    parser.add_argument(
        "--reset-collections",
        action="store_true",
        help="先删除已有 Milvus 集合再重建（完全清空重来）",
    )
    parser.add_argument(
        "--description",
        default="compliance safety rebuild",
        help="版本描述（记录在 kb_versions 表中）",
    )
    args = parser.parse_args()

    result = rebuild(reset_collections=args.reset_collections, description=args.description)
    # 输出 JSON 结果（ensure_ascii=False 保留中文）
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


