"""
Data ingestion module for processing, summarizing, and embedding conversations.
"""

from ingestion.summarizer import ConversationSummarizer, SummarizerConfig, Provider
from ingestion.conversation_loader import (
    ConversationLoader,
    LoaderConfig,
    ColumnMapping,
    load_conversations
)
from ingestion.embedder import SummaryEmbedder

__all__ = [
    "ConversationSummarizer",
    "SummarizerConfig",
    "Provider",
    "ConversationLoader",
    "LoaderConfig",
    "ColumnMapping",
    "load_conversations",
    "SummaryEmbedder"
]
