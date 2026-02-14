#!/usr/bin/env python3
"""
Evaluate the vector similarity detection pipeline on a labeled test dataset.

Runs detection on every sample and reports accuracy, precision, recall, and F1.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --test-dataset path/to/test.csv --sim-k 0.95
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataloader import load_malicious_dataset
from src.detection import SimilarityDetector
from src.embeddings import create_embeddings
from src.evaluation import run_evaluation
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
        description="Evaluate the detection pipeline on labeled test data.",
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
        "--test-dataset",
        type=str,
        default=None,
        help="Override path to labeled test CSV dataset.",
    )
    parser.add_argument(
        "--sim-k",
        type=float,
        default=None,
        help="Override similarity threshold (default from config: 0.98).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Override torch device (e.g. "cpu", "cuda:0").',
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Write detailed results to a JSON file.",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)

    # Apply overrides
    device = args.device or config["embeddings"]["device"]
    sim_k = args.sim_k if args.sim_k is not None else config["detection"]["sim_k"]
    malicious_path = args.malicious_dataset or config["data"]["malicious_dataset"]
    test_path = args.test_dataset or config["data"]["test_dataset"]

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

    # Step 4-5: Run evaluation
    detector = SimilarityDetector(vector_store, sim_k=sim_k)
    results = run_evaluation(detector, test_path)

    # Print metrics
    metrics = results["metrics"]
    print(f"\n{'='*60}")
    print(f"  Evaluation Results (sim_k={sim_k})")
    print(f"{'='*60}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1 Score:  {metrics['f1']:.4f}")
    print(f"{'='*60}\n")

    # Write JSON output if requested
    if args.output_json:
        output_path = Path(args.output_json)
        output_data = {
            "config": {"sim_k": sim_k, "device": device},
            "metrics": metrics,
            "predictions": results["predictions"],
        }
        with open(output_path, "w") as f:
            json.dump(output_data, f, indent=2)
        logger.info("Detailed results written to %s", output_path)


if __name__ == "__main__":
    main()
