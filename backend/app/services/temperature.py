"""Temperature scaling, checked on out-of-fold predictions before it is used (#146).

A model's probabilities can rank well and still be over- or under-confident: the app's log loss on many-class tasks
was its weakest number (Brier 0.151 on TabArena against 0.121-0.127 for the others; on MIC worse than predicting the
class shares, #140). Temperature scaling divides the model's log-probabilities by one number T before the softmax.
T > 1 softens over-confident probabilities, T < 1 sharpens timid ones. Being one number applied to every class, it
never changes which answer a row is given, so accuracy is unchanged, and with two answers AUC is unchanged too. With
more, one answer's probabilities can be reordered across rows, so the one-vs-rest AUC can move slightly.

Since 28 December 2026 each class also gets an offset added to its scaled log-probability (for two answers this is
Platt's correction). One number can make probabilities more or less confident but cannot move them towards a class's
real frequency, and that is what the app's balanced class weights (#140) push them away from: on TabArena's most
lopsided targets the app's Brier score was two to three times the forest's (seismic-bumps 0.185 against 0.058,
coil2000 0.133 against 0.061). The offsets can change which class has the highest probability, so the answer a row is
given is still the uncorrected model's: the balanced weighting keeps deciding (#140's rare-class recall), and the
probabilities state the chance. With two answers the correction is monotone, so AUC is unchanged.

The question is only whether it helps on this data, and it is answered without the test set: T is fitted on the
chosen model's out-of-fold probabilities from all but one fold and scored by log loss on that fold, for every fold.
It is applied when that lowers the log loss by at least 1% on average and on at least two folds in three. The model is then
wrapped in scikit-learn's own `CalibratedClassifierCV(method="temperature")`, fitted on folds of the training rows
like the other calibration methods, so the saved model and the exported script are what they are for those.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-12
MIN_GAIN = 0.01


def _log_loss(p: np.ndarray, y_index: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y_index)), y_index], EPS, 1.0))))


def scaled(p: np.ndarray, temperature: float, bias=None) -> np.ndarray:
    logits = np.log(np.clip(p, EPS, 1.0)) / temperature
    if bias is not None:
        logits = logits + np.asarray(bias, dtype=float)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit(p: np.ndarray, y_index: np.ndarray) -> float:
    """The temperature that minimises log loss on these probabilities, searched on log T in [1/20, 20]."""
    found = minimize_scalar(lambda log_t: _log_loss(scaled(p, float(np.exp(log_t))), y_index),
                            bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(found.x))


def fit_with_bias(p: np.ndarray, y_index: np.ndarray) -> tuple[float, np.ndarray]:
    """The temperature and per-class offsets (the first class's fixed at 0) that minimise log loss."""
    return _fit_temperature_and_bias(p, y_index)


@dataclass
class Check:
    temperature: float
    bias: tuple
    folds_better: int
    folds: int
    log_loss_before: float
    log_loss_after: float

    @property
    def helps(self) -> bool:
        # A real gain, not a rounding: at least 1% lower log loss, and on at least two folds in three. On cmc a gain
        # of 0.04% on 10 of 15 folds came out slightly worse on the held-out rows.
        return (
            self.log_loss_after <= (1 - MIN_GAIN) * self.log_loss_before
            and self.folds_better * 3 >= 2 * self.folds
        )

    def as_dict(self) -> dict:
        return {
            "method": "temperature",
            "temperature": round(self.temperature, 4),
            "bias": [round(float(b), 4) for b in self.bias],
            "folds_better": self.folds_better,
            "folds": self.folds,
            "log_loss_before": round(self.log_loss_before, 4),
            "log_loss_after": round(self.log_loss_after, 4),
            "applied": self.helps,
        }


def check(folds: list, y, classes: tuple) -> Check | None:
    """Nested check on out-of-fold predictions (`ensembling.FoldPredictions`, all in `classes` order): for each fold, T
    fitted on the others and log loss compared on it. None when there are fewer than two folds or the classes do not
    line up."""
    if len(folds) < 2 or any(f.classes != classes for f in folds):
        return None
    index = {c: i for i, c in enumerate(classes)}
    y = np.asarray(y).astype(str)
    try:
        targets = [np.array([index[v] for v in y[f.rows]]) for f in folds]
    except KeyError:
        return None
    before, after, better = [], [], 0
    for k, fold in enumerate(folds):
        others = [i for i in range(len(folds)) if i != k]
        p_train = np.concatenate([folds[i].values for i in others])
        y_train = np.concatenate([targets[i] for i in others])
        t, offsets = fit_with_bias(p_train, y_train)
        b = _log_loss(fold.values, targets[k])
        a = _log_loss(scaled(fold.values, t, offsets), targets[k])
        before.append(b)
        after.append(a)
        better += a < b
    t_all, bias_all = fit_with_bias(np.concatenate([f.values for f in folds]), np.concatenate(targets))
    return Check(t_all, tuple(bias_all), int(better), len(folds), float(np.mean(before)), float(np.mean(after)))


# --- the estimator (#146) --------------------------------------------------------------------------------------------
# Written here rather than taken from scikit-learn's CalibratedClassifierCV(method="temperature"): on the benchmark's
# cmc task that fitted an inverse temperature of 0.00005, flattening every probability to one third (log loss 0.92 to
# 1.10) while the out-of-fold check above found T = 1.08. Self-contained (numpy, scipy and scikit-learn only) because
# `model_export` copies its source into train_model.py, so the script fits exactly what the app fitted.

from scipy.optimize import minimize as _minimize  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin, clone  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402


def _fit_temperature_and_bias(p, target):
    """log T in [1/20, 20] and one offset per class after the first (in [-10, 10]), by L-BFGS-B on log loss."""
    k = p.shape[1]
    clipped = np.log(np.clip(p, 1e-12, 1.0))
    rows = np.arange(len(target))

    def loss(params):
        z = clipped / np.exp(params[0])
        z[:, 1:] += params[1:]
        z = z - z.max(axis=1, keepdims=True)
        log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-np.mean(np.maximum(log_p[rows, target], np.log(1e-12))))

    bounds = [(np.log(0.05), np.log(20.0))] + [(-10.0, 10.0)] * (k - 1)
    found = _minimize(loss, np.zeros(k), method="L-BFGS-B", bounds=bounds)
    return float(np.exp(found.x[0])), np.concatenate([[0.0], found.x[1:]])


class TemperatureScaled(ClassifierMixin, BaseEstimator):
    """A classifier whose probabilities are corrected by one fitted temperature and one offset per class.

    Both are fitted on out-of-fold probabilities over `cv` (folds of the rows it is fitted on), then the model is
    fitted on all of them. The answer a row is given is the uncorrected model's: only the probabilities change."""

    def __init__(self, estimator=None, cv=5):
        self.estimator = estimator
        self.cv = cv

    def fit(self, X, y):
        y = np.asarray(y)
        folds = list(self.cv.split(X, y)) if hasattr(self.cv, "split") else self.cv
        out_of_fold = cross_val_predict(clone(self.estimator), X, y, cv=folds, method="predict_proba")
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        index = {c: i for i, c in enumerate(self.classes_)}
        target = np.array([index[v] for v in y])
        self.temperature_, self.bias_ = _fit_temperature_and_bias(out_of_fold, target)
        return self

    def predict_proba(self, X):
        z = np.log(np.clip(self.estimator_.predict_proba(X), 1e-12, 1.0)) / self.temperature_
        z = z + getattr(self, "bias_", 0.0)  # a model saved before the offsets has none
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.estimator_.predict(X)


def source() -> str:
    """The estimator as text, for train_model.py, with the imports it needs."""
    import inspect

    return (
        "import numpy as np\n"
        "from scipy.optimize import minimize as _minimize\n"
        "from sklearn.base import BaseEstimator, ClassifierMixin, clone\n"
        "from sklearn.model_selection import cross_val_predict\n\n\n"
        + inspect.getsource(_fit_temperature_and_bias)
        + "\n\n"
        + inspect.getsource(TemperatureScaled)
    )
