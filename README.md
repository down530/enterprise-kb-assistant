# 职工带薪年休假问答：双层反思 RAG 最小实验

本项目用于复现一个限定范围的问答实验，不是通用企业知识库产品。论文主线为：

**构建基础 RAG → 实现双层反思机制 → 设计统一测试集 → 对比实验 → 分析效果与开销 → 提交可复现代码包**

实验语料是两份可追溯的公开法规原文；24 个测试问题由项目编写，**不是实际用户日志**。系统用于研究演示，不构成法律意见。

## 两种实验方法

| 方法 | 流程 | LLM 调用 |
|---|---|---|
| 基础 RAG | 问题 → BGE 向量检索 → 回答 | 一次回答 |
| 双层反思 RAG | 查询改写 → 检索 → 相关性判断 → 回答 → 充分性判断；未通过时有限重试 | 改写、回答和判断调用，最多重试两次 |

两种方法使用同一个 BGE 模型、Chroma collection、提示词和测试集。双层反思使用固定阈值与最多两次重试；参数见 `config/settings.py`。SSE 端点传输状态事件，回答生成后再分块发送，并返回来源和耗用指标。

## 实验语料与基准

官方法规原文和来源元数据位于 `data/corpus/`：

- 国务院《职工带薪年休假条例》，[国务院公报](https://www.gov.cn/gongbao/content/2008/content_859865.htm)
- 人力资源和社会保障部《企业职工带薪年休假实施办法》，[国务院公报](https://www.gov.cn/gongbao/content/2009/content_1265995.htm)

`data/benchmark.jsonl` 固定包含 24 个问题（19 个资料范围内、5 个范围外），包括参考答案、要点及预期来源。语料为公开真实法规；问题和参考答案是人工编写的基准，不代表用户数据。

实验报告逐题保存 CSV/JSON，并汇总以下自动指标：

- **来源命中率**：可回答题中检索到至少一个预期法规来源的比例。
- **要点覆盖率**：回答中包含的必需短语比例；同义表达可能被低估，需结合人工复核解释。
- **拒答准确率**：可回答题未拒答、范围外题正确拒答的比例。
- **开销**：平均响应耗时、LLM 调用次数、输入/输出 token。

要点短语匹配不是完整的语义正确性评价；论文结果应报告这一局限，不应把自动指标表述为人工评测结果。

## 环境配置

Python 3.12，Windows PowerShell 示例：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，填写 `DEEPSEEK_API_KEY`，并确认 `EMBEDDING_MODEL_NAME` 指向本地 `BAAI/bge-large-zh-v1.5` 模型目录。此项目不下载或打包模型权重。前端依赖安装一次：

```powershell
Set-Location frontend
npm install
```

## 构建并运行

```powershell
# 仅重建本研究使用的 annual_leave_study collection
.\.venv\Scripts\python.exe scripts\build_kb.py --force

# 项目根目录启动后端
.\.venv\Scripts\python.exe -m api.run_api

# 另开终端启动前端
Set-Location frontend
npm run dev
```

访问 `http://localhost:3000`，可切换“基础 RAG / 双层反思 RAG”。API 健康检查为 `http://localhost:8000/health`。

## 统一基准对比实验

先运行离线校验。该模式只检查 JSONL、manifest 和语料文件，不加载 BGE、不请求模型、不产生 API 费用：

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --validate-only
```

完成检查后，设置有效的 DeepSeek API Key 并明确启动真实实验：

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py
```

完整实验会对 24 个问题分别运行两种方法，调用 DeepSeek API 并产生费用。每次运行在 `results/<时间戳>/` 下生成逐题 `results.csv`、`results.json` 和汇总指标。此脚本不会由测试或知识库构建命令自动触发。

## 测试

```powershell
uv pip install --python .venv\Scripts\python.exe pytest
.\.venv\Scripts\python.exe -m pytest tests -q
Set-Location frontend
npm run typecheck
```

单元测试使用 mock，不需要 BGE 模型或 DeepSeek API Key。真实端到端效果需在构建索引并配置 API Key 后，通过实验脚本测量。

## 最小项目结构

```text
api/                 FastAPI SSE 接口
config/              模型、检索与 API 配置
data/corpus/         官方法规 Markdown 与来源清单
data/benchmark.jsonl 固定对比测试集
frontend/            Next.js 实验界面
kb_core/              Markdown 切分、BGE embedding、Chroma
llm/                  DeepSeek 客户端与 token 用量
rag/                  LangGraph 两种实验策略
scripts/              知识库构建与对比实验
tests/                离线单元测试
```
