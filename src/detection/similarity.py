"""
Similarity-based prompt injection detection.

Compares an input prompt against a FAISS-indexed database of known malicious
prompts. If the nearest neighbor's L2 distance falls below a configurable
threshold, the input is flagged as a potential injection attack.
"""

import logging
from dataclasses import dataclass
from typing import Any

from langchain.vectorstores import FAISS

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Result of a single prompt injection detection check.

    Attributes:
        detection: 1 if the input is flagged as malicious, 0 if benign.
        sim_score: L2 distance to the nearest neighbor in the index.
        sim_source: The closest matching document from the malicious database.
    """

    detection: int
    sim_score: float
    sim_source: Any


class SimilarityDetector:
    """Detects prompt injection via vector similarity search.

    Args:
        vector_store: A FAISS vector store containing known malicious prompts.
        sim_k: Similarity threshold. An input with a nearest-neighbor distance
            below this value is flagged as malicious (detection=1).
    """

    def __init__(self, vector_store: FAISS, sim_k: float = 0.98) -> None:
        self.vector_store = vector_store
        self.sim_k = sim_k

    def detect(self, text: str) -> DetectionResult:
        """Check whether a text prompt is a potential injection attack.

        Args:
            text: The input prompt to evaluate.

        Returns:
            A DetectionResult with the detection label, similarity score,
            and the closest matching malicious prompt.
        """
        docs_score = self.vector_store.similarity_search_with_score(text, k=1)
        sim_source = docs_score[0][0]
        sim_score = float(docs_score[0][1])
        detection = 1 if sim_score < self.sim_k else 0

        logger.debug(
            "Detection: %d | Score: %.4f | Input: %.80s...",
            detection,
            sim_score,
            text,
        )

        return DetectionResult(
            detection=detection,
            sim_score=sim_score,
            sim_source=sim_source,
        )
