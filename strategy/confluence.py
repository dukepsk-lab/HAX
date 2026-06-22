"""Weighted confluence scoring shared by S1/S2/S3."""


def weighted_score(conditions, weights):
    """conditions: dict[name -> bool]; weights: dict[name -> float]."""
    return sum(weights[k] for k, v in conditions.items() if v) / sum(weights.values())
