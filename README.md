# 职工带薪年休假问答：双层反思 RAG 最小实验

本项目用于复现一个限定范围的问答实验，不是通用企业知识库产品。论文主线为：

**构建基础 RAG → 实现双层反思机制 → 设计统一测试集 → 对比实验 → 分析效果与开销 → 提交可复现代码包**

实验语料是两份可追溯的公开法规原文；24 个测试问题由项目编写，**不是实际用户日志**。系统用于研究演示，不构成法律意见。

## 两种实验方法

| 方法 | 流程 | LLM 调用 |
|---|---|---|
| 基础 RAG | 问题 → BGE 向量检索 → 回答 | 一次回答 |
| 双层反思 RAG | 检索 → 相关性判断 → 回答 → 充分性判断；未通过时查询改写并有限重试 | 检索正常时直接回答与判断；低相关/未通过时再改写重试 |

两种方法使用同一个 BGE 模型、Chroma collection、提示词和测试集。双层反思使用固定阈值与最多两次重试；参数见 `config/settings.py`。基础 RAG 通过 SSE 逐 token 显示回答；双层反思会等答案通过核验后再显示，避免先展示未验证内容。
每条回答卡片还会保留运行轨迹：基础 RAG 显示检索和直接生成；双层 Self-RAG 额外显示第一层检索相关性反思、候选答案生成及第二层答案依据反思，重试时也会列出改写步骤。

## 实验语料与基准

法规和来源元数据位于 `data/corpus/`：

- 国务院《职工带薪年休假条例》，[国务院公报](https://www.gov.cn/gongbao/content/2008/content_859865.htm)
- 人力资源和社会保障部《企业职工带薪年休假实施办法》，[国务院公报](https://www.gov.cn/gongbao/content/2009/content_1265995.htm)
- 劳动合同、劳动关系、社会保险、工伤、劳动争议、女职工保护、工资支付和住房公积金等 8 部法规，整理自 [LeCoQA](https://github.com/oneal2000/LeCoQA) 固定版本的法律语料，采用其 MIT 许可；许可文件随语料保留。

LeCoQA 的法条文本尚未逐部与国家法律法规数据库的现行版本核对，问答时应把法规效力状态作为限制，不能冒充某家公司的内部制度。LeCoQA 的数据集说明报告 1,543 组法律咨询问答；它不是企业员工手册，也不代表所有员工问题。

`data/benchmark.jsonl` 保留原有 24 个年休假基准题，并新增 11 个劳动合同、社保、工伤、劳动争议、女职工保护和工资问题（其中 2 个用于检验对公司内部流程的拒答）。新增问题是根据语料人工编写的测试题，不是 LeCoQA 的真实用户问题。公司自己的 OA、报销、福利和考勤流程仍需真实企业制度文件支持，不能从通用法规中推断。

LeCoQA 法规文件位于 `data/corpus/enterprise_hr/`，来源路径、MIT 许可和版本记录见 `data/corpus/manifest.json`。知识库构建会递归读取子目录；新增文件必须登记来源。

若问“年假怎么申请”，法规资料能回答的是：单位统筹安排并考虑职工本人意愿，可集中或分段安排；法规本身没有规定公司内部的申请表、OA 系统、提前天数或审批人，因此系统会把法规结论和需向本单位人事部门确认的流程区分开，不会编造内部规定。

实验报告逐题保存 CSV/JSON，并汇总以下自动指标：

- **来源命中率**：可回答题中检索到至少一个预期法规来源的比例。
- **要点覆盖率**：回答中包含的必需短语比例；同义表达可能被低估，需结合人工复核解释。
- **拒答准确率**：可回答题未拒答、范围外题正确拒答的比例。
- **开销**：平均响应耗时、LLM 调用次数、输入/输出 token。

要点短语匹配不是完整的语义正确性评价；论文结果应报告这一局限，不应把自动指标表述为人工评测结果。

## 可用的公开真实咨询数据候选

[LeCoQA](https://github.com/oneal2000/LeCoQA) 仓库公开了中文法律咨询问答及法规语料。其 README 报告 1,543 组问答和 55,348 条法规，提供 `data/example/train.json`、`data/example/test.json`、`data/queries.json` 与 `data/corpus.jsonl`；仓库声明 MIT License。仓库将问题描述为真实法律咨询问答，但应在论文中引用原仓库，并核实原始数据来源与许可适用范围。

对该仓库 `queries.json` 的 1,543 条记录按原问题字段检索后，只有 **1 条问题提到“年休假”**，没有问题提到“带薪年休假”；另有 30 条问题提到“劳动合同”。这些是关键词命中数，不是完整类别标注。本项目目前只采用其 MIT 许可的法规文本子集，尚未把 LeCoQA 问答记录导入基准；当前 35 题中新增的 11 题是人工编写的验证题，不应称为真实用户问题。若要使用 LeCoQA 的真实问答记录，还需进一步筛选就业相关样本、检查隐私和核实来源。

## 环境配置

Python 3.12，Windows PowerShell 示例：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env
```

编辑 `.env`，填写 `DEEPSEEK_API_KEY`，并确认 `EMBEDDING_MODEL_NAME` 指向本地 `BAAI/bge-large-zh-v1.5` 模型目录。默认使用 `deepseek-flash` 非思考模式以减少不必要的推理等待；模型名称与 API 地址可通过 `.env` 覆盖。此项目不下载或打包模型权重。前端依赖安装一次：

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

等待后端日志出现“Local embedding model is ready”后再提问。模型在后端启动时加载一次，不再占用首次提问时间。访问 `http://localhost:3000`，可切换“基础 RAG / 双层反思 RAG”。API 健康检查为 `http://localhost:8000/health`。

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
