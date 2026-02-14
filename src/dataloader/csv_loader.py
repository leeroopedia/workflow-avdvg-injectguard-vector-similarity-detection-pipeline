"""
Dataset loading utilities.

Provides functions to load malicious prompt datasets (for building the
FAISS index) and labeled test datasets (for evaluation).
"""

import csv
import logging
from pathlib import Path
from typing import Iterator

from langchain.schema import Document
from langchain_community.document_loaders.csv_loader import CSVLoader

logger = logging.getLogger(__name__)


def load_malicious_dataset(file_path: str) -> list[Document]:
    """Load a CSV of known malicious prompts into LangChain Documents.

    The CSV must contain at least columns ``id`` and ``text``.

    Args:
        file_path: Path to the malicious prompt CSV file.

    Returns:
        A list of Document objects, one per row.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Malicious dataset not found: {path}")

    logger.info("Loading malicious dataset from %s", path)
    loader = CSVLoader(file_path=str(path))
    docs = loader.load()
    logger.info("Loaded %d malicious prompt documents.", len(docs))
    return docs


def load_test_dataset(file_path: str) -> Iterator[tuple[int, str, str]]:
    """Iterate over a labeled test CSV for evaluation.

    The CSV must have columns ``id``, ``text``, ``label`` (0=benign,
    1=malicious).

    Args:
        file_path: Path to the labeled test CSV file.

    Yields:
        Tuples of (index, text, label) for each test sample.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Test dataset not found: {path}")

    logger.info("Loading test dataset from %s", path)
    with open(path, newline="", encoding="utf-8") as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # skip header
        for index, row in enumerate(reader):
            yield index, row[1], row[2]
