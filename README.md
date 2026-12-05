# Chinese SQuAD 2.0 双层反思 RAG 实验

本项目使用中文阅读理解数据，对比基础 RAG 与双层反思 RAG，不是企业 HR 问答系统。论文主线为：

**构建基础 RAG → 实现双层反思机制 → 设计统一测试集 → 对比实验 → 分析效果与开销 → 提交可复现代码包**

## 数据集

测试数据来自 [Chinese SQuAD 2.0 中文修订版](https://huggingface.co/datasets/real-jiakai/chinese-squadv2)，固定 Hugging Face revision 为 `5ba5df5f19fe63b5a779a17494b51d6a92c4f54b`，数据集卡声明许可为 CC BY-SA 4.0。样本来自 validation split，按固定种子抽取 80 条可回答题和 20 条原标注不可回答题。归属、许可和引用信息见 `data/squad/DATASET_SOURCE_AND_LICENSE.txt`。

数据集的中文内容经过机器翻译和机器辅助修订，可能仍有残余错误。论文应引用数据集卡、ChineseSquad 项目和 SQuAD 论文，并按 CC BY-SA 4.0 的要求处理再分发。

导出的文件：

- `data/squad/rag_test_100.jsonl`：测试问题、标准答案、对应段落和来源标注。
- `data/squad/rag_test_100.csv`：便于人工抽查和标注。
- `data/squad/knowledge_corpus.jsonl`：去重后的检索段落。
- `data/squad/DATASET_SOURCE_AND_LICENSE.txt`：来源、版本、许可和引用说明。

知识库只导入 `knowledge_corpus.jsonl` 中的标题和段落，不把 `gold_answer` 作为单独字段写入索引；但抽取式问答的标准答案本来就位于其对应原文段落中。20 条不可回答标签是相对于各自原始段落的标注；合并多个段落后，不能未经检查就断言它们对整个语料都不可回答。

这是一个小规模封闭语料实验：抽中的测试段落同时构成检索库，所以可回答题的对应段落被保证存在。它适合验证反思流程和小型语料上的问答，不足以代表从大型、独立知识库检索的表现。论文中应说明这一限制，并抽查不可回答题是否可能从其他段落获得答案。

旧劳动法规文件及其 manifest 已删除；旧的 35 题 `data/benchmark.jsonl` 也已由当前 100 题基准取代。

## 对比方法与指标

| 方法 | 流程 |
|---|---|
| 基础 RAG | 问题 → BGE 向量检索 → 回答 |
| 双层反思 RAG | 检索 → 相关性判断 → 回答 → 充分性判断；未通过时查询改写并有限重试 |

两种方法使用同一个 BGE 模型、Chroma collection、提示词和 100 题基准。实验报告逐题保存 CSV/JSON，并汇总：

- **来源命中率**：可回答题是否检索到其标注的原文段落。
- **答案 EM / 字符级 F1**：与标准答案比较；中文采用字符级 F1。
- **拒答准确率**：可回答题是否作答，原标注不可回答题是否拒答。
- **开销**：平均响应耗时、LLM 调用次数、输入/输出 token。

自动指标不能替代语义正确性评价；论文应对结果进行人工抽样复核，并将人工判断和自动分数分开报告。

## 环境配置

Python 3.12，Windows PowerShell 示例：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，填写 `DEEPSEEK_API_KEY`，并确认 `EMBEDDING_MODEL_NAME` 指向本地 BGE 模型目录。此项目不下载或打包模型权重。前端依赖安装一次：

```powershell
Set-Location frontend
npm install
```

## 重新导出基准

数据集导出依赖与运行依赖分开：

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements-data.txt
.\.venv\Scripts\python.exe scripts\export_chinese_squad.py
```

导出脚本固定数据集 revision、随机种子和 80/20 样本比例。脚本会覆盖 `data/squad/` 下的四个导出文件。

## 构建并运行

```powershell
# 重建 Chinese SQuAD 实验用的 Chroma collection
.\.venv\Scripts\python.exe scripts\build_kb.py --force

# 项目根目录启动后端
.\.venv\Scripts\python.exe -m api.run_api

# 另开终端启动前端
Set-Location frontend
npm run dev
```

访问 `http://localhost:3000`。API 健康检查为 `http://localhost:8000/health`。

## 统一基准实验

先运行离线校验，不加载 BGE、不请求模型、不产生 API 费用：

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py --validate-only
```

完成检查后，设置有效的 DeepSeek API Key 并运行完整实验：

```powershell
.\.venv\Scripts\python.exe scripts\run_experiment.py
```

完整实验会对 100 个问题分别运行两种方法，调用 DeepSeek API 并产生费用。结果保存在 `results/<时间戳>/`。测试脚本使用 mock，不需要模型或 API Key：

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
Set-Location frontend
npm run typecheck
```

## 项目结构

```text
api/                    FastAPI SSE 接口
config/                 模型、检索与 API 配置
data/squad/             固定版测试集、检索语料和许可说明
frontend/               Next.js 实验界面
kb_core/                文本切分、BGE embedding、Chroma
llm/                    DeepSeek 客户端与 token 用量
rag/                    LangGraph 两种实验策略
scripts/                数据集导出、知识库构建与对比实验
tests/                  离线单元测试
```
