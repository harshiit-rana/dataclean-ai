"""A weighted ensemble of the candidates, chosen on their out-of-fold predictions (#145).

The strongest AutoML systems win mostly by combining models rather than picking one. Here the combination is
Caruana et al.'s greedy ensemble selection (ICML 2004): start empty and, a fixed number of times, add (with
replacement) the candidate whose predictions most improve the average. A model added k times out of n gets weight
k/n. It is chosen on out-of-fold predictions -- every row predicted by a model that was not fitted on it -- so no
test row decides anything.

The weights are chosen on the same rows they would be scored on, which flatters them. So the ensemble's score is
itself cross-validated: for each fold, the weights are chosen on the other folds' predictions only and applied to
that fold. That score, fold by fold, is what the one-standard-error rule compares with the single models', and an
ensemble is kept only if it beats every simpler candidate by more than one standard error (complexity rank 4,
`modeling.one_standard_error_choice`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Greedy additions. 25 is enough for the weights to settle on a handful of candidates (Caruana uses ~50 over
# hundreds of models; AutoGluon defaults to 25).
ITERATIONS = 25


@dataclass
class FoldPredictions:
    """One model's predictions for one validation fold: the row positions and what it predicted for them
    (class probabilities in `classes` order, or numbers)."""

    rows: np.ndarray
    values: np.ndarray
    classes: tuple | None = None


def metric_value(metric: str, y_true, values: np.ndarray, classes: tuple | None) -> float:
    """The score sklearn's scorer of this name gives these predictions; higher is better (log loss negated)."""
    from sklearn.metrics import log_loss, r2_score, roc_auc_score

    if metric == "r2":
        return float(r2_score(y_true, values))
    labels = tuple(classes or ())
    if metric == "roc_auc":
        return float(roc_auc_score(np.asarray(y_true) == labels[1], values[:, 1]))
    if metric == "neg_log_loss":
        return float(-log_loss(y_true, np.clip(values, 1e-15, 1.0), labels=list(labels)))
    if metric == "accuracy":
        return float(np.mean(np.asarray(labels)[np.argmax(values, axis=1)] == np.asarray(y_true)))
    raise ValueError(f"No ensemble metric for {metric!r}")


def greedy_weights(predictions: dict[str, np.ndarray], y_true, metric: str, classes: tuple | None,
                   iterations: int = ITERATIONS) -> dict[str, float]:
    """Caruana's selection with replacement. Returns each model's weight (they sum to one); models never picked
    are left out. Ties go to the model listed first, which callers order simplest first."""
    names = list(predictions)
    chosen: list[str] = []
    total = None
    best_prefix, best_score = None, -np.inf
    for _ in range(iterations):
        scores = []
        for name in names:
            candidate = predictions[name] if total is None else (total + predictions[name])
            scores.append(metric_value(metric, y_true, candidate / (len(chosen) + 1), classes))
        pick = int(np.argmax(scores))
        chosen.append(names[pick])
        total = predictions[names[pick]].copy() if total is None else total + predictions[names[pick]]
        if scores[pick] > best_score + 1e-12:
            best_score, best_prefix = scores[pick], list(chosen)
    counts = pd.Series(best_prefix or chosen[:1]).value_counts()
    return {name: float(count / counts.sum()) for name, count in counts.items()}


def combine(predictions: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    names = list(weights)
    total = predictions[names[0]] * weights[names[0]]
    for name in names[1:]:
        total = total + predictions[name] * weights[name]
    return total


@dataclass
class EnsembleScore:
    weights: dict[str, float]
    fold_scores: list[float]
    score: float
    std: float


def _pooled(folds: list[FoldPredictions]) -> tuple[np.ndarray, np.ndarray]:
    rows = np.concatenate([f.rows for f in folds])
    values = np.concatenate([f.values for f in folds])
    return rows, values


def cross_validated(oof: dict[str, list[FoldPredictions]], y, metric: str) -> EnsembleScore | None:
    """The ensemble's weights on all the out-of-fold predictions, and its score with the weights for each fold
    chosen on the other folds only. None when the candidates cannot be combined (different folds, or classes that
    do not line up) or fewer than two were scored."""
    names = [n for n, folds in oof.items() if folds]
    if len(names) < 2:
        return None
    count = len(oof[names[0]])
    if any(len(oof[n]) != count for n in names) or count < 2:
        return None
    classes = oof[names[0]][0].classes
    for n in names:
        for i, fold in enumerate(oof[n]):
            if fold.classes != classes or not np.array_equal(fold.rows, oof[names[0]][i].rows):
                return None
    y = np.asarray(pd.Series(y).astype(str) if classes is not None else y)

    fold_scores = []
    for held in range(count):
        others = [i for i in range(count) if i != held]
        train_preds = {n: _pooled([oof[n][i] for i in others])[1] for n in names}
        train_rows = _pooled([oof[names[0]][i] for i in others])[0]
        weights = greedy_weights(train_preds, y[train_rows], metric, classes)
        rows = oof[names[0]][held].rows
        held_preds = {n: oof[n][held].values for n in names}
        try:
            fold_scores.append(metric_value(metric, y[rows], combine(held_preds, weights), classes))
        except ValueError:
            return None  # a fold with one class only: not scorable, so not comparable either

    all_rows = _pooled(oof[names[0]])[0]
    weights = greedy_weights({n: _pooled(oof[n])[1] for n in names}, y[all_rows], metric, classes)
    return EnsembleScore(
        weights=weights,
        fold_scores=[round(s, 6) for s in fold_scores],
        score=round(float(np.mean(fold_scores)), 4),
        std=round(float(np.std(fold_scores)), 4),
    )
