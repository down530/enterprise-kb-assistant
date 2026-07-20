# 企业知识库助手 — Enterprise Knowledge Base Assistant

**企业知识库助手**

基于 **RAG（检索增强生成）+ LangGraph Self-RAG** 的企业内部知识库问答系统。支持多格式文档导入、BGE 中文语义检索、部门级 RBAC 权限隔离、Self-RAG 双层反思回路和来源溯源。

> 知识库内容参考人社部官方员工手册范本、辽宁省 IT 系统运维地方标准(DB21/T 1799.3)、
> GB/T 36626-2018 信息安全运维管理指南等**公开制度模板**编写，使用通用描述，
> 标注「示例范本，仅供参考」，不涉及特定企业的真实数据。

---

## 技术架构

```
用户上传文档 → 解析(5种格式) → 文本切分(500字/片) → BGE向量化(1024维) → ChromaDB存储
                                                                 ↓
用户提问 → LangGraph StateGraph 编排
    │
    ├─ router_node: LLM 意图分类（rewrite / direct）
    ├─ rewrite_node: 查询改写（口语化→检索关键词）
    ├─ embed_search_node: BGE 向量化 + ChromaDB 检索（+RBAC 部门过滤）
    ├─ grade_node: 第一层反思 — 检索层相关性评分（阈值 0.45）
    │     └─ 不达标 → 改写重试（最多 2 次）
    ├─ generate_node: DeepSeek 生成带溯源回答
    ├─ judge_answer_node: 第二层反思 — 生成层答案充分性评估
    │     └─ 不充分 → 回退改写重试（最多 2 次）
    └─ fallback_node: 兜底回复
              ↓
         FastAPI SSE 流式传输 → Next.js 前端逐字渲染
```

---

## 技术栈

| 组件 | 选型 | 说明 |
|------|------|------|
| LLM | DeepSeek (`deepseek-chat`) | OpenAI 兼容接口，通过 LangChain ChatOpenAI 调用 |
| Embedding | BAAI/bge-large-zh-v1.5 | 本地 CPU 运行，优先从缓存加载 |
| 向量数据库 | ChromaDB | 纯向量存储模式，cosine 距离，持久化到 `chroma_db/` |
| RAG 框架 | LangChain + LangGraph | StateGraph 有向图编排，InMemorySaver 跨轮次记忆 |
| Self-RAG | 双层反思回路 | 第一层：检索层相关性评分；第二层：生成层答案充分性评估 |
| 后端 API | FastAPI | RESTful 接口 + SSE 流式传输（`text/event-stream`） |
| 前端 | Next.js 15 + React 19 + Tailwind CSS | App Router，客户端组件 SSE 流式渲染 |
| 文档解析 | python-docx / pdfplumber / python-pptx / markdown | 5 种格式全覆盖 |
| 权限控制 | 部门级 RBAC | ChromaDB `$contains` 元数据过滤 |

---

## Self-RAG 双层反思机制

这是本项目的核心亮点，区别于传统单向 RAG Pipeline：

| 层级 | 节点 | 判断方式 | 不通过时动作 |
|------|------|---------|-------------|
| **第一层：检索层** | `grade_node` | `check_relevance_threshold` Tool 检查 ChromaDB 余弦相似度是否 ≥ 0.45 | 触发 `rewrite_node` 改写查询并重试（最多 2 次） |
| **第二层：生成层** | `judge_answer_node` | `judge_relevance` Tool 让 DeepSeek 评估生成答案是否充分回答问题 | 回退到 `rewrite_node` 改写查询重试（最多 2 次） |

```
START → router → embed_search → grade(检索层反思) → generate → judge_answer(生成层反思) → END
                              ↑         │                          │
                              └── rewrite ←── 不达标重试(≤2次) ────┘
```

- **router_node**：LLM 判断问题是否需要查询改写（口语化表达 → rewrite，明确关键词 → direct）
- **retry_count**：通过 LangGraph `operator.add` reducer 累加，超过 `MAX_RETRIES=2` 后停止循环
- **跨轮次记忆**：`InMemorySaver` Checkpointer + `thread_id` 实现多轮对话上下文保持

---

## 项目结构

```
enterprise-kb-assistant/
├── config/
│   └── settings.py              # 全局配置（API Key/模型/阈值/用户等）
├── kb_core/                     # 知识库核心管道
│   ├── ingest.py                # 多格式文档解析器（含部门映射 dept_map）
│   ├── chunking.py              # 文本切分（RecursiveCharacterTextSplitter）
│   ├── embedding.py             # BGE 本地 Embedding（local-files-first 策略）
│   └── vector_store.py          # ChromaDB 管理器（纯向量存储 + RBAC 过滤）
├── llm/
│   └── deepseek_client.py       # DeepSeek API 封装（异步 + 同步兼容）
├── rag/                         # RAG 链路 & LangGraph 状态图
│   ├── graph.py                 # LangGraph StateGraph 核心编排（Self-RAG 两层反思）
│   ├── chain.py                 # RAGChain 薄封装层（兼容旧接口）
│   ├── prompt_templates.py      # 系统提示词 + 引用模板
│   ├── safety.py                # 安全护栏（相关性阈值检查 + 兜底回复）
│   ├── query_rewriter.py        # LLM 查询改写（口语化→检索关键词）
│   └── tools.py                 # LangChain Tools（查询改写/相关性评分/答案评估）
├── rbac/                        # 权限控制
│   ├── models.py                # 用户/部门数据模型（含 4 个预置演示用户）
│   └── engine.py                # RBAC 过滤引擎
├── services/
│   └── kb_service.py            # 高层编排服务
├── api/
│   └── run_api.py               # FastAPI SSE 流式问答接口
├── frontend/                    # Next.js 15 前端
│   ├── src/app/page.tsx          # 聊天界面（SSE 逐字渲染）
│   └── package.json              # Next.js + React 19 + Tailwind CSS
├── ui/
│   └── app.py                   # [旧版] Streamlit 三 Tab 演示界面
├── scripts/
│   ├── seed_real_data.py        # 基于真实模板生成 6 份增强文档（21,000 字）
│   ├── seed_demo_data.py        # [旧] 原始合成数据生成脚本（已弃用）
│   └── build_kb.py              # 一键知识库构建（支持 --force / --data-dir）
├── tests/
│   ├── test_ingest.py           # 文档解析 + 切分测试（4 项）
│   └── test_rag_chain.py        # RAG + RBAC 端到端测试（5 项）
├── data/synthetic/              # 6 份知识库文档（.md 格式）
├── chroma_db/                   # ChromaDB 持久化数据（52 chunks）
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

> **总计：** 6 份文档 / ~21,000 字 / 52 个检索片段（chunks）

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
- ✅ **FastAPI SSE 流式传输** — 逐字 token 输出，降低首字延迟
- ✅ **Next.js 前端** — App Router + Tailwind CSS，SSE 客户端流式渲染
- ✅ **跨轮次对话记忆** — LangGraph InMemorySaver + thread_id 持久化上下文
- ✅ **知识库增量管理** — 支持上传新文档实时索引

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
pip install -r requirements.txt
cd frontend && npm install
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY=sk-xxxx
```

### 3. 生成数据 + 构建知识库

```bash
# 生成 6 份基于真实制度模板的企业文档（约 21,000 字）
python scripts/seed_real_data.py

# 强制重建 ChromaDB 向量库（首次需下载 BGE 模型 ~1.3GB）
python scripts/build_kb.py --force
```

### 4. 启动服务

```bash
# 启动 FastAPI 后端（端口 8000，SSE 流式问答）
python run_api.py

# 启动 Next.js 前端（端口 3000）
cd frontend && npm run dev
```

浏览器打开 `http://localhost:3000`

> 旧版 Streamlit 界面仍可使用：`streamlit run ui/app.py`

---

## 运行测试

```bash
# 文档解析 + 切分测试（4 项）
python tests/test_ingest.py

# RAG + RBAC 端到端测试（5 项）
python tests/test_rag_chain.py
```

| 测试文件 | 项目 | 验证内容 |
|---------|------|---------|
| `test_ingest.py` | 4 项 | md 解析(员工手册/报销/IT运维) + 文本切分 |
| `test_rag_chain.py` | 5 项 | HR 查询请假 / IT 查询报修 / RBAC 越权拦截 / 无关问题兜底 / 用户模型 |
| **总计** | **9/9** | **全部通过** |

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
| Windows GBK 编码 | 终端输出中文可能乱码 | 代码中避免使用 emoji；Streamlit 界面不受影响 |
| 外部网站安全策略拦截 | 无法直接下载 docx/pdf 原始文件 | 基于搜索获取的公开文本内容编写 markdown |
| HuggingFace 代理/SSL 错误 | 无法在线获取数据集和模型 | BGE 模型已缓存本地；数据不依赖外部下载 |
| ChromaDB 文件锁 | 重建知识库时可能报 PermissionError | 关闭所有 Python 进程后重试；使用 `--force` 参数 |
| DeepSeek API 依赖网络 | 离线环境无法生成回答 | 检索结果仍可返回，但无 LLM 生成回答 |
| InMemorySaver | 重启后跨轮次记忆丢失 | 可替换为 SQLiteSaver 实现持久化 |

---

## 项目来源与声明

- **数据声明：** 知识库文档内容基于人社部官方范本、国家/地方标准等**公开资料**编写，使用通用描述，标注「示例范本，仅供参考」，不包含任何特定企业的真实公司名、人名、地址、营收数据
- **协作规范：** 严格遵守 Agent 宪法 — 文件前置大纲确认、内容真实性约束、不跨权限操作、资源使用汇总
- **项目路径：** `D:\Claude Project demo\enterprise-kb-assistant\`
- **最近更新：** 2026-07-20 — README 同步至实际代码架构（LangGraph + Next.js + FastAPI SSE）
