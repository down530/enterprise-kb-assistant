"""
全局配置 — 单一配置源
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── 项目根目录 ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── DeepSeek LLM ──
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"  # 或 "deepseek-reasoner"

# ── HuggingFace 网络配置 ──
# 解决代理/SSL问题：使用国内镜像 + 禁用代理
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("NO_PROXY", "hf-mirror.com,huggingface.co,cdn-lfs.huggingface.co,cas-bridge.xethub.hf.co")

# ── Embedding ──
EMBEDDING_MODEL_NAME = r"D:\Download\bge-large-zh-v1.5"
EMBEDDING_DIM = 1024

# ── 向量数据库 ──
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / "chroma_db")
CHROMA_COLLECTION_NAME = "enterprise_kb"

# ── 文本切分 ──
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ── 检索 ──
RETRIEVE_TOP_K = 5
RELEVANCE_THRESHOLD = 0.45  # 低于此值触发"我不知道"。BGE中文模型实测：合法问题0.53-0.79，无关问题0.28
MAX_RETRIES = 2

# ── API ──
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
FRONTEND_ORIGIN = os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")

# ── 演示界面 ──
DEMO_USER_MAP = {
    "张三": {"department": "hr", "role": "employee"},
    "李四": {"department": "it", "role": "employee"},
    "王五": {"department": "finance", "role": "manager"},
    "赵六": {"department": "admin", "role": "admin"},
}
ADMIN_DEPARTMENTS = ["admin"]  # admin 可见全部文档
