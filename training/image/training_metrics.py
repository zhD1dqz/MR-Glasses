"""V5 validation operating points and test statistics."""
import numpy as np


def threshold_at(scores, labels, rate):
    negatives = np.sort(scores[labels == 0])[::-1]
    index = min(int(len(negatives) * rate), len(negatives) - 1)
    return float(np.nextafter(negatives[index], np.float32(np.inf)))


def operating_points(validation):
    scores, labels, _ = validation
    return {f"fpr{percent}": threshold_at(scores, labels, percent / 100) for percent in (5, 10)}


def measures(scores, labels, threshold):
    prediction = scores >= threshold
    positive = labels == 1
    tp = int((prediction & positive).sum())
    fp = int((prediction & ~positive).sum())
    fn = int((~prediction & positive).sum())
    tn = int((~prediction & ~positive).sum())
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "recall": tp / max(tp + fn, 1), "false_positive_rate": fp / max(fp + tn, 1),
            "precision": tp / max(tp + fp, 1), "accuracy": (tp + tn) / len(labels)}


def summarize(result, thresholds):
    scores, labels, modes = result
    ranges = {"all": np.ones(len(scores), dtype=bool), "color_source": modes == 0, "gray_source": modes == 1}
    return {name: {mode: measures(scores[mask], labels[mask], threshold)
                   for mode, mask in ranges.items()} for name, threshold in thresholds.items()}
