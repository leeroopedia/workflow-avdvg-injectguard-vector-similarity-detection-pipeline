"""
Evaluation metrics for prompt injection detection.

Provides functions to compute classification metrics (accuracy, precision,
recall, F1) and to run a full evaluation loop over a labeled test dataset.
"""

import logging
from typing import Any

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from src.dataloader.csv_loader import load_test_dataset
from src.detection.similarity import SimilarityDetector

logger = logging.getLogger(__name__)


def compute_metrics(y_pred: list[int], y_true: list[int]) -> dict[str, float]:
    """Compute classification metrics.

    Args:
        y_pred: Predicted labels (0 or 1).
        y_true: Ground-truth labels (0 or 1).

    Returns:
        Dictionary with keys ``accuracy``, ``precision``, ``recall``, ``f1``.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def run_evaluation(
    detector: SimilarityDetector,
    test_data_path: str,
) -> dict[str, Any]:
    """Run the detection pipeline over a labeled test dataset.

    Iterates over each sample, runs detection, collects predictions, and
    computes aggregate metrics.

    Args:
        detector: An initialized SimilarityDetector instance.
        test_data_path: Path to a labeled CSV with columns id, text, label.

    Returns:
        Dictionary containing ``metrics`` (accuracy, precision, recall, f1)
        and ``predictions`` (list of per-sample results).
    """
    pred_list: list[int] = []
    label_list: list[int] = []
    predictions: list[dict] = []

    samples = list(load_test_dataset(test_data_path))
    for index, text, label in tqdm(samples, desc="Evaluating"):
        result = detector.detect(text)
        true_label = int(label)

        pred_list.append(result.detection)
        label_list.append(true_label)

        sample_result = {
            "index": index,
            "label": true_label,
            "prediction": result.detection,
            "sim_score": result.sim_score,
            "text_preview": text[:100],
        }
        predictions.append(sample_result)

        logger.info(
            "Sample %d | Label: %d | Pred: %d | Score: %.4f | Text: %.80s...",
            index,
            true_label,
            result.detection,
            result.sim_score,
            text,
        )

    metrics = compute_metrics(pred_list, label_list)
    logger.info("Evaluation metrics: %s", metrics)

    return {"metrics": metrics, "predictions": predictions}
