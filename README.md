# 制度合规与安全作业RAG系统演示

制度合规与安全作业RAG系统演示是一个最小可运行的 RAG Demo。它保留了一条完整问答链路：用户提问、追问改写、查询变体、FAQ/文档混合检索、CrossEncoder 重排、Prompt 组装、LLM 生成答案、返回引用来源与检索诊断。

这个仓库的目标不是做完整企业级平台，而是用尽量少的代码保留 RAG 工程闭环。

## 功能范围

- FastAPI Web API 和静态前端页面
- 制度合规与安全作业示例场景：制度合规、工业运维、安全作业
- FAQ CSV 入库
- Markdown、PDF、Word、PPT、CSV、Excel 文档加载
- Milvus Dense + BM25 混合检索
- BGE-M3 本地 embedding
- BGE reranker 本地重排
- OpenAI 兼容 LLM 接口，默认示例为 DashScope
- MySQL 记录当前激活知识库版本
- 不依赖 Milvus/MySQL 的轻量单元测试

## 目录结构

```text
compliance-safety-rag-demo/
  app.py                         # FastAPI 入口
  qa_core/                       # RAG 核心逻辑
  scripts/                       # 命令行工具
  scenarios/enterprise_knowledge # 示例知识库数据
  static/                        # 前端页面
  tests/                         # 单元测试
```

## 环境要求

- Python 3.11+
- MySQL
- Milvus
- 本地 embedding 模型：`models/bge-m3`
- 本地 reranker 模型：`models/bge-reranker-large`
- 一个 OpenAI 兼容的 LLM API Key

`models/` 目录默认被 `.gitignore` 排除，因为本地模型权重通常有数 GB，不适合直接提交到 GitHub。模型文件需要手动放到上面的路径，或者通过 `.env` 指向你自己的本地路径。

## 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果你的终端提示 `Python was not found`，说明 Windows 当前没有配置可用的 Python 解释器。先安装 Python 3.11+，并确认 `python --version` 能正常输出版本号。

## 配置

复制 `.env.example` 为 `.env`，然后按你的本地环境修改：

```env
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=change-me
MYSQL_DATABASE=subjects_kg

MILVUS_URI=http://127.0.0.1:19530

EMBEDDING_MODEL_PATH=models/bge-m3
RERANKER_MODEL_PATH=models/bge-reranker-large

LLM_MODEL=qwen-plus
DASHSCOPE_API_KEY=replace-with-your-key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_TIMEOUT=60
```

`.env` 不要提交到 GitHub。

## 运行测试

这些测试只覆盖纯函数和本地样例数据，不需要启动 MySQL 或 Milvus。

```powershell
python -m pytest -q
```

## 初始化知识库

确认 MySQL 和 Milvus 已经由你手动启动后，执行：

```powershell
python scripts\rebuild.py --description "compliance safety init"
```

成功后会输出类似：

```json
{
  "scenario_id": "enterprise_knowledge",
  "kb_version": "kb_enterprise_knowledge_20260729_120000_a1b2c3d4",
  "faq_records": 6,
  "doc_chunks": 12,
  "activated": true
}
```

注意：`scripts\rebuild.py --reset-collections` 会清空并重建对应的 Milvus collection，只应在确认数据可丢弃时手动使用。

## 启动 Web Demo

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8010
```

浏览器打开：

```text
http://127.0.0.1:8010/
```

## 命令行提问

```powershell
python scripts\ask.py "动火作业票需要哪些审批？"
python scripts\ask.py "设备点检发现异常怎么处理？" --source-filter operations
python scripts\ask.py "那监护要求呢？" --history "动火作业票需要哪些审批？"
```

## 常见问题

### 缺少 Python 依赖

页面或命令行提示 `No module named ...` 时，通常说明启动本项目的 Python 环境不是安装依赖的环境。请先激活虚拟环境，再执行启动命令。

### 没有当前知识库版本

如果 `/health` 中的 `active_kb_version` 显示 `not_ready`，先执行知识库初始化命令。

### LLM 鉴权失败

如果提示 LLM 鉴权失败，检查 `.env` 中的 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_BASE_URL` 是否匹配。

### 首次查询较慢

首次查询会加载本地 BGE embedding 和 reranker 模型，CPU 环境下会更慢。后续查询会复用进程内缓存。
