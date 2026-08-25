import json
from pathlib import Path


DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "civicintel_real_world_benchmark_v2.json"
)


def load_evaluation_pairs() -> list[dict]:
    """
    Load the CivicIntel semantic evaluation benchmark.
    """
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Evaluation dataset must contain a JSON list.")

    return data


EVALUATION_PAIRS = load_evaluation_pairs()