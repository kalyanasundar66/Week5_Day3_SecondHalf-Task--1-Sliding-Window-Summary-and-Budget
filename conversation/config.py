
import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

# LLM configuration
LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER",
    "ollama"
).lower()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434/v1"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:1.5b"
)

# System prompt
SYSTEM_PROMPT = """
You are a helpful AI assistant.

Remember important information shared by the user.
Provide accurate and clear answers.
Use conversation summaries when older messages
are no longer available in the conversation history.
"""

# Token budgets
SYSTEM_BUDGET = 500
HISTORY_BUDGET = 3000
CONTEXT_BUDGET = 2000
OUTPUT_BUDGET = 1000

TOTAL_BUDGET = (
    SYSTEM_BUDGET
    + HISTORY_BUDGET
    + CONTEXT_BUDGET
    + OUTPUT_BUDGET
)

# Memory configuration
SUMMARY_THRESHOLD = 2000
MAX_RECENT_TURNS = 5
SUMMARY_TARGET_TOKENS = 1000
