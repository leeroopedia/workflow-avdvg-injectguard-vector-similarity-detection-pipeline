#!/usr/bin/env python3
"""
Build and optionally save a FAISS vector index from a malicious prompt dataset.

This is useful for pre-computing the index so that detection and evaluation
scripts can load it directly instead of rebuilding each time.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --save-path index/malicious_prompts
    python scripts/build_index.py --config config/default.yaml --save-path index/store
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataloader import load_malicious_dataset
from src.embeddings import create_embeddings
from src.vectorstore import build_vector_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a FAISS index from a malicious prompt dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--malicious-dataset",
        type=str,
        default=None,
        help="Override path to malicious prompt CSV dataset.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Override torch device (e.g. "cpu", "cuda:0").',
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Directory path to save the FAISS index for later reuse.",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    device = args.device or config["embeddings"]["device"]
    malicious_path = args.malicious_dataset or config["data"]["malicious_dataset"]

    # Step 1: Initialize embeddings
    logger.info("Initializing embedding model...")
    embeddings = create_embeddings(
        model_name=config["embeddings"]["model_name"],
        device=device,
        normalize_embeddings=config["embeddings"]["normalize_embeddings"],
    )

    # Step 2: Load malicious dataset
    docs = load_malicious_dataset(malicious_path)

    # Step 3: Build vector store
    vector_store = build_vector_store(docs, embeddings)
    logger.info("Vector store built with %d documents.", len(docs))

    # Optionally save to disk
    if args.save_path:
        save_dir = Path(args.save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        vector_store.save_local(str(save_dir))
        logger.info("FAISS index saved to %s", save_dir)
    else:
        logger.info(
            "Index built in-memory only. Use --save-path to persist to disk."
        )

    logger.info("Done.")


if __name__ == "__main__":
    main()
