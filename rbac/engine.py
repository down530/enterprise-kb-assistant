"""
RBAC 引擎 — 部门过滤评估
"""
from rbac.models import User


def can_access_department(user: User, target_department: str) -> bool:
    """
    判断用户是否可以访问指定部门的文档。

    Args:
        user: 当前用户
        target_department: 目标部门

    Returns:
        True 表示可以访问
    """
    return target_department in user.accessible_departments


def filter_documents_by_user(documents: list[dict], user: User) -> list[dict]:
    """
    根据用户权限过滤文档列表。

    Args:
        documents: 文档元数据列表（每项含 'access_scope' 键）
        user: 当前用户

    Returns:
        用户有权查看的文档列表
    """
    if user.is_admin:
        return documents

    return [
        doc for doc in documents
        if any(can_access_department(user, dept) for dept in doc.get("access_scope", []))
    ]
