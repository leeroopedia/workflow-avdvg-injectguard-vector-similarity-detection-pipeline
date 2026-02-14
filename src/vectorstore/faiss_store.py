"""
FAISS vector store construction.

Builds an in-memory FAISS index from a collection of LangChain Documents
using a provided embedding model. The index supports fast approximate
nearest-neighbor search for prompt injection detection.
"""

import logging
from typing import Optional

from langchain.embeddings.base import Embeddings
from langchain.schema import Document
from langchain.vectorstores import FAISS

logger = logging.getLogger(__name__)


def build_vector_store(
    documents: list[Document],
    embeddings: Embeddings,
) -> FAISS:
    """Build a FAISS vector store from documents and an embedding model.

    Each document is embedded and inserted into a FAISS index for
    efficient nearest-neighbor retrieval.

    Args:
        documents: List of LangChain Document objects (e.g. malicious prompts).
        embeddings: An initialized embedding model instance.

    Returns:
        A FAISS vector store instance ready for similarity search.
    """
    logger.info("Building FAISS vector store from %d documents...", len(documents))
    vector_store = FAISS.from_documents(documents, embeddings)
    logger.info("FAISS vector store built successfully.")
    return vector_store
