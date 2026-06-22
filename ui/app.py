"""
Streamlit 前端 — 企业知识库助手
三 Tab：知识库管理 | 对话问答 | 管理员
"""
import sys
from pathlib import Path

# 项目根目录加入 sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import streamlit as st
from services.kb_service import KnowledgeBaseService
from rbac.models import DEMO_USERS, User


# ═══════════════════════════════════════════════
# 页面配置
# ═══════════════════════════════════════════════
st.set_page_config(
    page_title="企业知识库助手",
    page_icon="📚",
    layout="wide",
)

# 简洁 CSS
st.markdown("""
<style>
    .source-box {
        background: #f0f2f6;
        border-radius: 8px;
        padding: 10px 15px;
        margin-top: 10px;
        font-size: 0.85em;
    }
    .fallback-msg {
        color: #e67e22;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════
# 会话状态初始化
# ═══════════════════════════════════════════════
if "kb_service" not in st.session_state:
    st.session_state.kb_service = KnowledgeBaseService()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "current_user" not in st.session_state:
    st.session_state.current_user = DEMO_USERS["张三"]  # 默认 HR


def get_service() -> KnowledgeBaseService:
    return st.session_state.kb_service


# ═══════════════════════════════════════════════
# 侧边栏 — 用户角色
# ═══════════════════════════════════════════════
with st.sidebar:
    st.title("📚 企业知识库助手")
    st.markdown("---")

    st.subheader("当前用户")
    user_name = st.selectbox(
        "选择身份",
        list(DEMO_USERS.keys()),
        index=0,
        key="user_selector",
    )
    st.session_state.current_user = DEMO_USERS[user_name]
    user = st.session_state.current_user

    st.info(f"**部门**: {user.department}\n\n**角色**: {user.role}")
    if user.is_admin:
        st.success("管理员 — 可查看全部文档")
    else:
        st.caption(f"仅可访问 {user.department} 部门文档")

    st.markdown("---")
    st.caption("湖北大学 AI 智能体实训 · 企业知识库助手")


# ═══════════════════════════════════════════════
# Tab 布局
# ═══════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["📁 知识库管理", "💬 对话问答", "⚙️ 管理员"])

# ── Tab 1: 知识库管理 ──
with tab1:
    st.header("知识库管理")
    service = get_service()

    col1, col2 = st.columns([3, 2])

    with col1:
        st.subheader("上传新文档")
        uploaded = st.file_uploader(
            "拖拽或点击上传（支持 .docx .pdf .md .txt .pptx）",
            type=["docx", "pdf", "md", "txt", "pptx"],
            key="file_uploader",
        )
        if uploaded is not None:
            with st.spinner("正在处理文档..."):
                # 保存到临时目录
                import tempfile
                tmp_dir = Path(tempfile.mkdtemp())
                tmp_path = tmp_dir / uploaded.name
                tmp_path.write_bytes(uploaded.getvalue())

                try:
                    service.rag_chain.ingest_document(tmp_path)
                    st.success(f"文档《{uploaded.name}》已成功索引！")
                    st.rerun()
                except Exception as e:
                    st.error(f"处理失败: {e}")

    with col2:
        st.subheader("知识库统计")
        stats = service.get_stats()
        st.metric("文档数", stats["total_documents"])
        st.metric("总片段数", stats["total_chunks"])

    st.markdown("---")
    st.subheader("已索引文档")

    docs = service.list_documents(user=user)
    if docs:
        for d in docs:
            with st.expander(f"《{d['filename']}》（{d['chunk_count']} 片段）"):
                st.text(f"类型: {d['filetype']}")
                st.text(f"可访问部门: {', '.join(d['access_scope'])}")
                if st.button("🗑️ 删除", key=f"del_{d['source_id']}"):
                    service.delete_document(d["filename"])
                    st.success(f"已删除《{d['filename']}》")
                    st.rerun()
    else:
        st.info("暂无文档（当前部门权限下无可查看文档）")


# ── Tab 2: 对话问答 ──
with tab2:
    st.header("智能问答")

    use_rewrite = st.toggle("启用查询改写（优化口语化问题）", value=True)

    # 聊天历史展示
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander("📎 参考来源"):
                        st.markdown(msg["sources"])

    # 输入区
    if prompt := st.chat_input("请输入你的问题..."):
        # 用户消息
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)

        # AI 回答
        with chat_container:
            with st.chat_message("assistant"):
                with st.spinner("思考中..."):
                    result = service.ask(prompt, user=user, use_rewrite=use_rewrite)
                    st.markdown(result["answer"])
                    if result["fallback"]:
                        st.markdown('<span class="fallback-msg">（知识库中未找到相关信息）</span>', unsafe_allow_html=True)
                    if result["sources"]:
                        with st.expander("📎 参考来源"):
                            st.markdown(result["sources"])

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })

    # 清空按钮
    col_btn1, col_btn2 = st.columns([1, 10])
    with col_btn1:
        if st.button("🗑️ 清空对话"):
            st.session_state.chat_history = []
            st.rerun()


# ── Tab 3: 管理员 ──
with tab3:
    st.header("管理员控制台")
    service = get_service()

    # 知识库状态
    st.subheader("知识库状态")
    stats = service.get_stats()

    col1, col2, col3 = st.columns(3)
    col1.metric("总片段数", stats["total_chunks"])
    col2.metric("总文档数", stats["total_documents"])
    col3.metric("当前用户", user.name)

    st.markdown("---")

    # 全部文档（管理员可见全部）
    st.subheader("全部文档列表")
    all_docs = service.vector_store.list_documents()
    if all_docs:
        import pandas as pd
        df = pd.DataFrame(all_docs)
        st.dataframe(
            df[["filename", "filetype", "access_scope", "chunk_count"]],
            use_container_width=True,
        )
    else:
        st.info("知识库为空，请先生成示例数据")

    st.markdown("---")
    st.subheader("维护操作")
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🔄 重建知识库（清除旧数据）", type="primary"):
            with st.spinner("重建中..."):
                from scripts.build_kb import build_knowledge_base
                build_knowledge_base(force_rebuild=True)
                st.session_state.kb_service = KnowledgeBaseService()
                st.success("知识库已重建！")
                st.rerun()
    with col_b:
        if st.button("🔢 生成示例文档"):
            with st.spinner("生成中..."):
                from scripts.seed_demo_data import generate_sample_documents
                generate_sample_documents(project_root / "data")
                st.success("示例文档已生成！请重建知识库。")

    st.markdown("---")
    st.subheader("RBAC 权限说明")
    st.markdown("""
    | 用户 | 部门 | 可访问文档 |
    |------|------|-----------|
    | 张三 | HR | 员工手册、考勤制度、报销流程 |
    | 李四 | IT | IT运维指南、组织架构 |
    | 王五 | Finance | 考勤制度、报销流程 |
    | 赵六 | Admin | 全部文档 |
    """)
