"""Pick approve/review/reject thresholds from a cost matrix."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DecisionThresholds:
    review: float
    reject: float
    expected_cost_per_application: float


def pick_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    cost_fn: float,
    cost_fp_review: float,
    cost_fp_reject: float,
) -> DecisionThresholds:
    """Sweep candidate (review, reject) pairs and minimise expected cost.

    Cost model (per application):
      - true negative   -> 0
      - false positive routed to "review"   -> cost_fp_review
      - false positive routed to "reject"   -> cost_fp_reject
      - false negative                       -> cost_fn
      - true positive (caught at review or reject) -> 0 (lost-fraud avoided)

    We assume reviewing is a partial save (already counted as positive caught)
    so a TP at review or reject both have zero cost. Returning the cost lets
    the caller log it as a metric.
    """

    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    quantiles = np.unique(np.quantile(y_score, np.linspace(0.5, 0.999, 60)))
    if quantiles.size < 2:
        quantiles = np.array([0.3, 0.7])

    best = DecisionThresholds(
        review=float(quantiles[0]),
        reject=float(quantiles[-1]),
        expected_cost_per_application=float("inf"),
    )
    n = max(len(y_true), 1)
    for review_t in quantiles[:-1]:
        for reject_t in quantiles:
            if reject_t <= review_t:
                continue
            review_mask = (y_score >= review_t) & (y_score < reject_t)
            reject_mask = y_score >= reject_t
            approve_mask = y_score < review_t

            fp_review = int(np.sum(review_mask & (y_true == 0)))
            fp_reject = int(np.sum(reject_mask & (y_true == 0)))
            fn = int(np.sum(approve_mask & (y_true == 1)))
            cost = (
                fp_review * cost_fp_review
                + fp_reject * cost_fp_reject
                + fn * cost_fn
            ) / n
            if cost < best.expected_cost_per_application:
                best = DecisionThresholds(
                    review=float(review_t),
                    reject=float(reject_t),
                    expected_cost_per_application=float(cost),
                )
    return best
