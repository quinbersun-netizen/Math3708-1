"""The shared binary decision rule for all experiment evaluations."""
from pathlib import Path

import numpy as np

THRESHOLD = 0.5
FIXED_RESULTS = Path(__file__).resolve().parent / "data" / "fixed_05"


def classify(probability):
    return (np.asarray(probability) >= THRESHOLD).astype(np.int8)


def balanced_accuracy(y, probability):
    positive = np.asarray(y) == 1
    if not positive.any() or positive.all():
        return None
    predicted = classify(probability)
    return float(0.5 * (predicted[positive].mean() + (1 - predicted[~positive]).mean()))
