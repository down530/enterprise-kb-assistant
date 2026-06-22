"""
RAG 链 + RBAC 端到端测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chain import RAGChain
from kb_core.vector_store import VectorStoreManager
from rbac.models import DEMO_USERS


def test_rag_hr_query():
    """HR 用户查询请假流程"""
    store = VectorStoreManager()
    chain = RAGChain(store)
    result = chain.query("请假怎么申请？", user_department="hr")
    assert not result["fallback"], "不应触发兜底"
    assert len(result["answer"]) > 20, "回答太短"
    assert result["relevant_docs"], "应返回相关文档"
    print(f"[PASS] HR 请假查询: {result['answer'][:80]}...")


def test_rag_it_query():
    """IT 用户查询报修"""
    store = VectorStoreManager()
    chain = RAGChain(store)
    result = chain.query("网络故障怎么处理？", user_department="it")
    assert not result["fallback"], "不应触发兜底"
    print(f"[PASS] IT 报修查询: {result['answer'][:80]}...")


def test_rbac_block():
    """IT 用户越权查 HR 文档，应被拒绝"""
    store = VectorStoreManager()
    chain = RAGChain(store)
    result = chain.query("员工福利有哪些？", user_department="it")
    assert result["fallback"], "应触发兜底（越权访问）"
    print(f"[PASS] RBAC 越权拦截: 正确触发兜底")


def test_fallback_out_of_scope():
    """查询知识库中完全不存在的内容"""
    store = VectorStoreManager()
    chain = RAGChain(store)
    result = chain.query("火星上的房价是多少？", user_department="admin")
    assert result["fallback"], "应触发兜底"
    print(f"[PASS] 无关问题兜底: {result['answer'][:50]}...")


def test_user_models():
    """测试用户模型"""
    admin = DEMO_USERS["赵六"]
    assert admin.is_admin
    assert len(admin.accessible_departments) == 4

    hr = DEMO_USERS["张三"]
    assert not hr.is_admin
    assert hr.accessible_departments == ["hr"]
    print(f"[PASS] 用户模型: admin可访问4部门, HR仅可访问1部门")


if __name__ == "__main__":
    test_user_models()
    test_rag_hr_query()
    test_rag_it_query()
    test_rbac_block()
    test_fallback_out_of_scope()
    print("\n[PASS] 全部 RAG/RBAC 测试通过")
