"""
RBAC 数据模型
"""
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class User:
    """用户信息"""
    user_id: str
    name: str
    department: str          # 部门: hr / it / finance / engineering
    role: Literal["admin", "manager", "employee"] = "employee"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def accessible_departments(self) -> list[str]:
        """返回该用户可访问的部门列表"""
        if self.is_admin:
            return ["hr", "it", "finance", "engineering"]
        return [self.department]


# 预置演示用户
DEMO_USERS = {
    "张三": User(user_id="u001", name="张三", department="hr", role="employee"),
    "李四": User(user_id="u002", name="李四", department="it", role="employee"),
    "王五": User(user_id="u003", name="王五", department="finance", role="manager"),
    "赵六": User(user_id="u004", name="赵六", department="admin", role="admin"),
}


def get_user(name: str) -> User | None:
    """根据姓名获取用户"""
    return DEMO_USERS.get(name)


def get_user_by_department(department: str) -> User | None:
    """根据部门获取第一个用户（用于 Streamlit 切换）"""
    for user in DEMO_USERS.values():
        if user.department == department:
            return user
    return None
