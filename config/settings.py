"""
Configuration settings loaded from environment variables.

Usage:
    from config.settings import QDRANT_URL, QDRANT_API_KEY
"""

import os
from pathlib import Path

# Load .env file if python-dotenv is available
try:
    from dotenv import load_dotenv

    # Look for .env in the project root
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, rely on system environment variables

# Qdrant Vector Database
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

# LLM APIs
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY", "")

# Inference servers
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
VLLM_URL = os.getenv("VLLM_URL", "")

# Qwen API (used in forum reasoning)
QWEN_API_KEY = os.getenv("QWEN_API_KEY", "")
QWEN_API_URL = os.getenv("QWEN_API_URL", "")

# =============================================================================
# Collection Names (Configurable per project)
# =============================================================================
# Default collection for training data
DEFAULT_COLLECTION = os.getenv("DEFAULT_COLLECTION", "training_data")

# Optional specialized collections
BOOKS_COLLECTION = os.getenv("BOOKS_COLLECTION", "")
FORUM_COLLECTION = os.getenv("FORUM_COLLECTION", "")
GUIDES_COLLECTION = os.getenv("GUIDES_COLLECTION", "")
TESTCASES_COLLECTION = os.getenv("TESTCASES_COLLECTION", "")

# =============================================================================
# Domain Configuration (Customize for your use case)
# =============================================================================
# Domain name for prompts and augmentation (e.g., "Oracle Fusion", "Salesforce", "SAP")
DOMAIN_NAME = os.getenv("DOMAIN_NAME", "Enterprise Software")

# Domain-specific expertise areas (comma-separated)
DOMAIN_EXPERTISE_AREAS = os.getenv(
    "DOMAIN_EXPERTISE_AREAS",
    "Technical Support,Implementation,Configuration,Integration"
).split(",")

# =============================================================================
# Embedding Configuration
# =============================================================================
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", "768"))
