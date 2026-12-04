"""
RBAC 数据模型
"""
from dataclasses import dataclass
from typing import Literal


@dataclass
class User:
    """用户信息"""
    user_id: str
    name: str
    department: str          # 部门: hr / it / finance / engineering
    role: Literal["admin", "manager", "employee"] = "employee"


# 预置演示用户
DEMO_USERS = {
    "张三": User(user_id="u001", name="张三", department="hr", role="employee"),
    "李四": User(user_id="u002", name="李四", department="it", role="employee"),
    "王五": User(user_id="u003", name="王五", department="finance", role="manager"),
    "赵六": User(user_id="u004", name="赵六", department="admin", role="admin"),
}
