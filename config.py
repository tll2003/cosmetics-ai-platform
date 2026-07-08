"""
全局配置管理 —— 加载 .env，集中管理所有 LLM / Embedding / 向量库配置
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── LLM 大模型 ──
    LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
    LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-placeholder")
    LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    LLM_TEMPERATURE = 0.3  # 需要稳定输出的场景偏低温度

    # ── Embedding（向量化）──
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_API_KEY = os.getenv(
        "EMBEDDING_API_KEY", os.getenv("DEEPSEEK_API_KEY", "sk-placeholder")
    )
    EMBEDDING_BASE_URL = os.getenv(
        "EMBEDDING_BASE_URL", os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    )

    # ── 向量数据库 ──
    CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_data")

    # ── RAG 参数 ──
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50
    RETRIEVAL_K = 5  # 检索返回条数
    HYDE_K = 3       # HyDE 假设文档数量

    # ── Agent 参数 ──
    MAX_ITERATIONS = 15       # Agent 最大推理步数
    REFLECTION_THRESHOLD = 7  # 低于此分触发 Self-Reflection 回环
    MAX_RETRY_ROUNDS = 2      # 最多回环次数

    # ── 飞书 ──
    FEISHU_WEBHOOK_URL = os.getenv("FEISHU_WEBHOOK_URL", "")

    # ── 数据库（示例）──
    SAMPLE_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "sample_ingredients.json")


config = Config()
