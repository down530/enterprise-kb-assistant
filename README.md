# 企业知识库助手 — Enterprise Knowledge Base Assistant

**企业知识库助手**

基于 **RAG（检索增强生成）+ LangGraph Self-RAG** 的企业内部知识库问答系统。支持多格式文档导入、BGE 中文语义检索、部门级 RBAC 权限隔离、Self-RAG 双层反思回路和来源溯源。

> 知识库内容参考人社部官方员工手册范本、辽宁省 IT 系统运维地方标准(DB21/T 1799.3)、
> GB/T 36626-2018 信息安全运维管理指南等**公开制度模板**编写，使用通用描述，
> 标注「示例范本，仅供参考」，不涉及特定企业的真实数据。

---

## 技术架构

```
本地文档 → 解析(5种格式) → 文本切分(500字/片) → BGE向量化 → ChromaDB存储
                                                                 ↓
用户提问 → LangGraph StateGraph 编排
    │
    ├─ rewrite: 查询改写（口语化→检索关键词）
    ├─ search: BGE 向量化 + ChromaDB 检索（+RBAC 部门过滤）
    ├─ grade: 第一层反思 — 检索层相关性评分（阈值 0.45）
    │     └─ 不达标 → 改写重试（最多 2 次）
    ├─ generate: DeepSeek 生成带溯源回答
    ├─ judge: 第二层反思 — 生成层答案充分性评估
    │     └─ 不充分 → 回退改写重试（最多 2 次）
    └─ fallback / finalize: 兜底回复或整理来源
              ↓
         FastAPI SSE 进度/回答/来源事件 → Next.js 前端渲染
```

---

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| LLM | DeepSeek (`deepseek-chat`) | OpenAI 兼容接口，通过 LangChain ChatOpenAI 调用 |
| Embedding | BAAI/bge-large-zh-v1.5 | 本地 CPU 运行，优先从缓存加载 |
| 向量数据库 | ChromaDB | 纯向量存储模式，cosine 距离，持久化到 `chroma_db/` |
| RAG 框架 | LangChain + LangGraph | StateGraph 有向图编排，进程内会话记忆（最多 128 个会话） |
| Self-RAG | 双层反思回路 | 第一层：检索层相关性评分；第二层：生成层答案充分性评估 |
| 后端 API | FastAPI | RESTful 接口 + SSE 状态、校验后回答分块和来源事件（`text/event-stream`） |
| 前端 | Next.js 15 + React 19 + Tailwind CSS | App Router，客户端组件 SSE 流式渲染 |
| 文档解析 | python-docx / pdfplumber / python-pptx / markdown | 5 种格式全覆盖 |
| 权限控制 | 部门级 RBAC | ChromaDB `$contains` 元数据过滤 |

---

## Self-RAG 双层反思机制

这是本项目的核心亮点，区别于传统单向 RAG Pipeline：

| 层级 | 节点 | 判断方式 | 不通过时动作 |
|------|------|---------|-------------|
| **第一层：检索层** | `grade` | 检查 ChromaDB 余弦相似度是否 ≥ 0.45 | 触发 `rewrite` 改写查询并重试（最多 2 次） |
| **第二层：生成层** | `judge` | 让 DeepSeek 评估生成答案是否充分且有资料支持 | 回退到 `rewrite` 改写查询重试（最多 2 次） |

```
START → rewrite(可选) → search → grade → generate → judge → finalize → END
                         ↑         │                 │
                         └── rewrite ←── 不达标重试 ─┘
```

- **retry_count**：记录反思触发的查询改写次数，达到 `MAX_RETRIES=2` 后停止循环
- **跨轮次记忆**：按演示用户隔离的 `thread_id`，仅保留最近 6 条消息和最多 128 个会话

---

## 项目结构

```
enterprise-kb-assistant/
├── config/
│   └── settings.py              # 全局配置（API Key/模型/阈值等）
├── kb_core/                     # 知识库核心管道
│   ├── ingest.py                # 多格式文档解析器（含部门映射 dept_map）
│   ├── chunking.py              # 文本切分（RecursiveCharacterTextSplitter）
│   ├── embedding.py             # BGE 本地 Embedding（local-files-first 策略）
│   └── vector_store.py          # ChromaDB 管理器（纯向量存储 + RBAC 过滤）
├── llm/
│   └── deepseek_client.py       # DeepSeek API 封装（异步 + 同步兼容）
├── rag/                         # RAG 链路 & LangGraph 状态图
│   ├── graph.py                 # LangGraph StateGraph 核心编排（Self-RAG 两层反思）
│   ├── chain.py                 # 同步兼容接口和 FastAPI 异步接口
│   ├── prompt_templates.py      # 系统提示词 + 引用模板
│   ├── safety.py                # 安全护栏（相关性阈值检查 + 兜底回复）
│   ├── query_rewriter.py        # LLM 查询改写（口语化→检索关键词）
├── rbac/                        # 权限控制
│   ├── models.py                # 用户/部门数据模型（含 4 个预置演示用户）
├── api/
│   └── run_api.py               # FastAPI SSE 问答接口
├── frontend/                    # Next.js 15 + Tailwind CSS 前端
│   ├── src/app/page.tsx          # 聊天界面（SSE 分块渲染）
│   └── package.json              # Next.js + React 19 + Tailwind CSS
├── scripts/
│   ├── seed_real_data.py        # 基于真实模板生成 6 份增强文档（21,000 字）
│   └── build_kb.py              # 一键知识库构建（支持 --force / --data-dir）
├── tests/
│   ├── test_ingest.py           # 文档解析 + 切分测试（4 项）
│   ├── test_rag_chain.py        # RAG + RBAC 端到端测试（4 项）
│   ├── test_graph.py            # Self-RAG 反思循环测试
│   └── test_api.py              # FastAPI SSE 接口测试
├── data/synthetic/              # 示例知识库文档
├── chroma_db/                   # ChromaDB 持久化数据
├── .env                         # 环境变量（API Key，不入版本控制）
├── .env.example                 # 环境变量模板
├── requirements.txt             # Python 依赖清单
└── README.md                    # 本文件
```

---

## 知识库文档

| 文档 | 字数 | 可访问部门 | 内容来源 |
|------|------|-----------|---------|
| `employee_handbook.md` | ~4,100 | HR | 人社部官方员工手册范本 |
| `attendance_policy.md` | ~2,800 | HR, Finance | 企业考勤管理通用模板 |
| `reimbursement_guide.md` | ~3,000 | Finance, HR | 企业财务报销制度通用模板 |
| `it_management.md` | ~3,900 | IT, Engineering | 辽宁省 IT 运维地方标准(DB21/T 1799.3) |
| `org_structure.md` | ~3,200 | Engineering, IT, HR, Finance | 公司法治理框架 + 行业组织设计 |
| `information_security.md` | ~4,000 | IT, Engineering, HR, Finance | 网络安全法 + GB/T 36626 + GB 17859 |

> 当前知识库构建结果：9 个源文件 / 53 个检索片段（chunks）

---

## 演示用户

| 用户 | 部门 | 角色 | 可见文档数 | 说明 |
|------|------|------|-----------|------|
| 张三 | HR | employee | 5 份 | 可查人事制度，不能看 IT 运维 |
| 李四 | IT | employee | 4 份 | 可查 IT 运维/安全，不能看 HR 薪酬福利 |
| 王五 | Finance | manager | 5 份 | 可查财务报销/考勤，不能看 IT 运维 |
| 赵六 | Admin | admin | 6 份 | 管理员，可见全部文档 |

---

## 功能特性

- ✅ **多格式文档导入** — 支持 docx / pdf / md / txt / pptx 五种格式
- ✅ **BGE 中文语义检索** — 本地运行 BAAI/bge-large-zh-v1.5，1024 维向量
- ✅ **LangGraph Self-RAG 双层反思** — 检索层评分 + 生成层评估，自动改写重试
- ✅ **DeepSeek 大模型生成** — 带来源引用的结构化回答（`[来源: 文档名]`）
- ✅ **部门级 RBAC 权限隔离** — ChromaDB 元数据过滤，IT 用户看不到 HR 文档
- ✅ **口语化查询改写** — "电脑死机了咋整" → 检索关键词
- ✅ **安全护栏** — 相关度 < 0.45 自动拒答，返回兜底提示
- ✅ **FastAPI SSE 流式传输** — 推送节点状态、反思通过后的回答分块和引用来源
- ✅ **Next.js 前端** — App Router + Tailwind CSS，SSE 客户端流式渲染
- ✅ **跨轮次对话记忆** — 有界进程内历史缓存 + thread_id，限制历史消息和会话数量

---

## RBAC 权限矩阵

|  | 员工手册 | 考勤制度 | 报销制度 | IT运维 | 组织架构 | 信息安全 |
|------|:--:|:--:|:--:|:--:|:--:|:--:|
| **张三 (HR)** | ✅ | ✅ | ✅ | — | ✅ | ✅ |
| **李四 (IT)** | — | — | — | ✅ | ✅ | ✅ |
| **王五 (Finance)** | — | ✅ | ✅ | — | ✅ | ✅ |
| **赵六 (Admin)** | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

---

## 安全护栏

| 参数 | 值 | 说明 |
|------|-----|------|
| 相关性阈值 | 0.45 | BGE 实测：合法问题 0.47-0.79，无关问题 0.28-0.32 |
| 检索 Top-K | 5 | 每次检索返回最相关的 5 个片段 |
| 最大重试次数 | 2 | Self-RAG 反思回路最多改写重试 2 次 |
| 兜底回复 | 「根据现有资料，我无法回答这个问题」 | 低相关度 + 越权访问统一触发 |

---

## 快速开始

### 1. 安装依赖

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
Set-Location frontend
npm install
```

### 2. 配置 API Key

```bash
Copy-Item .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-xxxx
```

### 3. 生成数据 + 构建知识库

```bash
# 生成 6 份基于真实制度模板的企业文档（约 21,000 字）
.\.venv\Scripts\python.exe scripts\seed_real_data.py

# 强制重建 ChromaDB 向量库（首次需下载 BGE 模型 ~1.3GB）
.\.venv\Scripts\python.exe scripts\build_kb.py --force
```

### 4. 启动服务

```bash
# 启动 FastAPI 后端（端口 8000，SSE 问答；在项目根目录运行）
.\.venv\Scripts\python.exe -m api.run_api

# 启动 Next.js 前端（端口 3000）
Set-Location frontend
npm run dev
```

浏览器打开 `http://localhost:3000`

---

## 运行测试

自动化测试需要单独安装 pytest（不属于运行时依赖）：

```bash
uv pip install --python .venv\Scripts\python.exe pytest
```

```bash
# 文档解析 + 切分测试（4 项）
.\.venv\Scripts\python.exe tests\test_ingest.py

# RAG + RBAC 端到端测试（4 项）
.\.venv\Scripts\python.exe tests\test_rag_chain.py

# Self-RAG / FastAPI SSE / 向量批处理单元测试
.\.venv\Scripts\python.exe -m pytest tests\test_graph.py tests\test_api.py tests\test_vector_store.py -q
```

| 测试文件 | 项目 | 验证内容 |
|---------|------|---------|
| `test_ingest.py` | 4 项 | md 解析(员工手册/报销/IT运维) + 文本切分 |
| `test_rag_chain.py` | 4 项 | HR 查询请假 / IT 查询报修 / RBAC 越权拦截 / 无关问题兜底 |
| `test_graph.py` | 7 项 | 检索层与生成层反思重试 / 重试上限 / 流式会话记忆与内存上限 |
| `test_api.py` | 2 项 | SSE 事件协议 / 拒绝未知演示身份 |
| `test_vector_store.py` | 1 项 | 分批写入保持片段 ID 连续 |
| **总计** | **18 项** | **RAG 集成测试需本地模型和 API Key** |

---

## 推荐提问示例

### 张三（HR 部门）
- "年假怎么申请？需要提前几天？"
- "新员工入职需要带什么材料？"
- "绩效考核有几个等级？"
- "如果我不舒服想请病假，要医生的条子吗？"

### 李四（IT 部门）
- "公司 WiFi 连不上咋办？"
- "密码多久换一次？有什么要求？"
- "电脑蓝屏了怎么处理？"
- "VPN 怎么连接？"

### 王五（Finance 部门）
- "差旅费报销要走什么流程？"
- "发票有什么要求？怎么识别假发票？"
- "多少钱以上的报销需要总经理审批？"

### 赵六（Admin 管理员 — 可跨部门提问）
- "公司有哪些部门？分别负责什么？"
- "信息安全事件分几个等级？"
- "员工手册里对考勤制度是怎么规定的？"

---

## 已知限制

| 限制 | 影响 | 缓解措施 |
|------|------|---------|
| 演示用户选择不是身份认证 | 可通过 API 请求伪造演示身份，不适用于公网或生产环境 | 部署前接入 SSO/JWT，并在服务端验证用户身份和部门权限 |
| Windows 终端编码 | 终端输出中文可能乱码 | 使用 UTF-8 终端编码 |
| 外部网站安全策略拦截 | 无法直接下载 docx/pdf 原始文件 | 基于搜索获取的公开文本内容编写 markdown |
| HuggingFace 代理/SSL 错误 | 无法在线获取数据集和模型 | BGE 模型已缓存本地；数据不依赖外部下载 |
| ChromaDB 文件锁 | 重建知识库时可能报 PermissionError | 关闭所有 Python 进程后重试；使用 `--force` 参数 |
| DeepSeek API 依赖网络 | 离线环境无法生成回答 | 检索结果仍可返回，但无 LLM 生成回答 |
| 进程内会话缓存 | 重启后跨轮次记忆丢失；每会话保留最近 6 条消息，最多缓存 128 个会话 | 需要持久化时可替换为 SQLiteSaver |

---

## 项目来源与声明

- **数据声明：** 知识库文档内容基于人社部官方范本、国家/地方标准等**公开资料**编写，使用通用描述，标注「示例范本，仅供参考」，不包含任何特定企业的真实公司名、人名、地址、营收数据
- **协作规范：** 严格遵守 Agent 宪法 — 文件前置大纲确认、内容真实性约束、不跨权限操作、资源使用汇总
- **项目路径：** `D:\Claude Project demo\enterprise-kb-assistant\`
- **最近更新：** 2026-07-20 — README 同步至实际代码架构（LangGraph + Next.js + FastAPI SSE）
