"""
Embedding model initialization.

Loads a sentence-transformer model via LangChain's HuggingFaceEmbeddings
wrapper. The model converts text prompts into dense vector representations
suitable for similarity search.
"""

import logging
from typing import Optional

from langchain.embeddings.huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


def create_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    normalize_embeddings: bool = True,
) -> HuggingFaceEmbeddings:
    """Initialize the sentence-transformer embedding model.

    Args:
        model_name: HuggingFace model identifier for the sentence encoder.
        device: Torch device string (e.g. "cpu", "cuda:0").
        normalize_embeddings: Whether to L2-normalize embeddings at encode
            time. When True, L2 distance in the embedding space corresponds
            directly to cosine distance.

    Returns:
        An initialized HuggingFaceEmbeddings instance.
    """
    logger.info("Loading embedding model: %s (device=%s)", model_name, device)

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize_embeddings},
    )

    logger.info("Embedding model loaded successfully.")
    return embeddings
