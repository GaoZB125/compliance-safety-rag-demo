"""命令行问答脚本 — 不启动 Web 服务，直接在终端向 制度合规与安全作业RAG系统演示 提问。

使用方式：
  python compliance-safety-rag-demo/scripts/ask.py "动火作业票需要哪些审批" --source-filter compliance
  python compliance-safety-rag-demo/scripts/ask.py "那监护要求呢" --history "动火作业票需要哪些审批"

输出：JSON 格式的完整答案（含来源引用、路由信息、检索统计）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 将 compliance-safety-rag-demo 根目录加入 Python 搜索路径，确保能够 import qa_core 包
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qa_core.pipeline import ask
from qa_core.runtime import dependency_error_message, friendly_runtime_error


def main() -> None:
    """CLI 入口 — 解析参数、执行问答、输出 JSON 结果。"""
    parser = argparse.ArgumentParser(description="Ask the compliance and safety RAG demo a question.")
    parser.add_argument("query", help="要问的问题")
    parser.add_argument("--history", action="append", default=[], help="历史对话记录（可多次指定）")
    parser.add_argument("--source-filter", default=None, help="按来源筛选（compliance / operations / security）")
    args = parser.parse_args()

    try:
        result = ask(args.query, history=args.history, source_filter=args.source_filter)
    except ModuleNotFoundError as exc:
        # 缺少 Python 依赖 → 输出安装提示到 stderr 并退出
        print(dependency_error_message(exc), file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        # 运行时错误 → 尝试转换为友好中文提示
        friendly = friendly_runtime_error(exc)
        if friendly:
            print(friendly, file=sys.stderr)
            sys.exit(1)
        raise

    # 输出 JSON 结果（ensure_ascii=False 保留中文）
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


