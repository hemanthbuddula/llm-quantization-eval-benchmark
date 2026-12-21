from typing import Sequence


def compute_keyword_f1(prediction: str, expected_keywords: Sequence[str]) -> float:
    """Compute token/phrase recall-precision F1 against expected structured entities."""
    pred_lower = prediction.lower()
    expected = [kw.lower() for kw in expected_keywords]
    if not expected:
        return 1.0

    hits = sum(1 for kw in expected if kw in pred_lower)
    recall = hits / len(expected)
    # Approximate precision penalizing verbose/off-topic output beyond expected terms
    pred_tokens = max(len(pred_lower.split()), 1)
    precision = min(1.0, (hits * 2.0) / pred_tokens) if hits > 0 else 0.0

    if precision + recall == 0:
        return 0.0
    return round(2 * (precision * recall) / (precision + recall), 4)