"""Temperature scaling, checked on out-of-fold predictions before it is used (#146)."""

from __future__ import annotations

import numpy as np
import pytest

from app.services import temperature
from app.services.ensembling import FoldPredictions

CLASSES = ("a", "b", "c")


def frame(sharpen: float, n: int = 900, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = rng.choice(CLASSES, n)
    index = np.array([CLASSES.index(v) for v in y])
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), index] += 1.0
    honest = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    p = temperature.scaled(honest, sharpen)
    folds = [FoldPredictions(r, p[r], CLASSES) for r in np.array_split(np.arange(n), 5)]
    return folds, y, p


def test_over_confident_probabilities_are_softened_and_it_says_so():
    folds, y, _ = frame(sharpen=0.4)
    found = temperature.check(folds, y, CLASSES)
    assert found.helps and found.temperature == pytest.approx(2.5, rel=0.15)
    assert found.log_loss_after < found.log_loss_before and found.folds_better == 5


def test_timid_probabilities_are_sharpened():
    folds, y, _ = frame(sharpen=3.0)
    found = temperature.check(folds, y, CLASSES)
    assert found.helps and found.temperature < 1


def test_honest_probabilities_are_left_alone():
    folds, y, _ = frame(sharpen=1.0)
    assert not temperature.check(folds, y, CLASSES).helps


def test_it_never_reorders_the_classes():
    _, _, p = frame(sharpen=0.4)
    assert (np.argmax(temperature.scaled(p, 2.5), axis=1) == np.argmax(p, axis=1)).all()


def test_each_folds_temperature_is_fitted_without_that_fold(monkeypatch):
    folds, y, _ = frame(sharpen=0.4)
    sizes = []
    real = temperature.fit_with_bias
    monkeypatch.setattr(temperature, "fit_with_bias", lambda p, t: sizes.append(len(t)) or real(p, t))
    temperature.check(folds, y, CLASSES)
    assert sizes == [720] * 5 + [900]


def test_folds_in_another_class_order_are_not_mixed():
    folds, y, _ = frame(sharpen=0.4)
    folds[2] = FoldPredictions(folds[2].rows, folds[2].values, ("b", "a", "c"))
    assert temperature.check(folds, y, CLASSES) is None


# --- in a train (#146) ------------------------------------------------------------------------------------------------

import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import pandas as pd  # noqa: E402

from app.services import model_export, modeling  # noqa: E402


@pytest.fixture
def three_classes() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 450
    a, b = rng.normal(0, 1, n), rng.normal(0, 1, n)
    label = np.where(a + 0.5 * rng.normal(0, 1, n) > 0.5, "high", np.where(b > 0, "mid", "low"))
    return pd.DataFrame({"a": a, "b": b, "noise": rng.normal(0, 1, n), "outcome": label})


@pytest.fixture
def temperature_helps(monkeypatch):
    """The out-of-fold check forced to say it helps, to exercise the path where the app applies it."""
    monkeypatch.setattr(
        modeling, "_temperature_check",
        lambda *a, **k: {"method": "temperature", "temperature": 1.3, "folds_better": 5, "folds": 5,
                         "log_loss_before": 0.9, "log_loss_after": 0.8, "applied": True},
    )


def _train(df, **kwargs):
    return modeling.train_candidates(
        df, target_column="outcome", task="classification",
        model_names=["logistic_regression", "random_forest_classifier"], include_deep_diagnostics=False, **kwargs,
    )


def test_the_app_applies_it_when_the_check_says_so_and_says_it_did(three_classes, temperature_helps):
    plain = modeling.train_candidates(
        three_classes, target_column="outcome", task="classification",
        model_names=["logistic_regression", "random_forest_classifier"], include_deep_diagnostics=False,
        calibration="none",
    )
    report = plain["calibration"]
    assert report["method"] == "temperature" and report["automatic"] is True
    assert report["check"]["applied"] is True
    assert report["before"]["accuracy"] == report["after"]["accuracy"]  # never changes the answer a row gets
    assert "log_loss" in report["before"] and "log_loss" in report["after"]


def test_a_method_the_user_chose_is_never_replaced(three_classes, temperature_helps):
    binary = three_classes.assign(outcome=np.where(three_classes["outcome"] == "high", "yes", "no"))
    result = _train(binary, calibration="sigmoid")
    assert result["calibration"]["method"] == "sigmoid"


def test_the_real_check_runs_on_the_folds_and_is_recorded(three_classes):
    result = _train(three_classes)
    check = result["selection"]["temperature"]
    assert check is not None and check["folds"] >= 2 and check["method"] == "temperature"
    applied = (result.get("calibration") or {}).get("method") == "temperature"
    assert applied == check["applied"]


def test_flipping_every_test_answer_changes_nothing_it_decided(three_classes, monkeypatch):
    honest = _train(three_classes)
    real_split = modeling.split_data
    swap = {"high": "low", "low": "mid", "mid": "high"}

    def flipped(*args, **kwargs):
        X_train, X_test, y_train, y_test = real_split(*args, **kwargs)
        return X_train, X_test, y_train, y_test.map(swap)

    monkeypatch.setattr(modeling, "split_data", flipped)
    rigged = _train(three_classes)
    assert rigged["selection"]["temperature"] == honest["selection"]["temperature"]
    assert (rigged.get("calibration") or {}).get("method") == (honest.get("calibration") or {}).get("method")


def test_the_exported_script_reproduces_the_corrected_model(three_classes, temperature_helps, tmp_path):
    result = _train(three_classes)
    script = model_export.build_training_script(result, file_name="data.csv")
    assert 'CALIBRATION_METHOD = "temperature"' in script or "CALIBRATION_METHOD = 'temperature'" in script
    three_classes.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "train_model.py").write_text(script, encoding="utf-8")
    done = subprocess.run([sys.executable, "train_model.py", "data.csv"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    chosen = next(r for r in result["results"] if r["model"] == result["best_model"])
    assert float(re.search(r"Accuracy:\s+([0-9.]+)", done.stdout).group(1)) == pytest.approx(chosen["metrics"]["accuracy"], abs=1e-4)



# --- per-class offsets (28 December 2026) -------------------------------------------------------------------------------


def _lopsided(n=3000, share=0.06, seed=3):
    """Two answers, the rarer 6% of rows, and probabilities pushed towards 50:50 the way balanced class weights push
    them: every row's odds multiplied by the inverse of the class ratio."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < share).astype(int)
    true_logit = np.log(share / (1 - share)) + 2.0 * (y - share) + rng.normal(0, 1.0, n)
    weighted = true_logit + np.log((1 - share) / share)
    p1 = 1 / (1 + np.exp(-weighted))
    return np.column_stack([1 - p1, p1]), y


def test_an_offset_moves_balanced_probabilities_back_to_the_real_rate():
    p, y = _lopsided()
    t_only = temperature.scaled(p, temperature.fit(p, y))
    t, bias = temperature.fit_with_bias(p, y)
    corrected = temperature.scaled(p, t, bias)
    assert temperature._log_loss(corrected, y) < 0.9 * temperature._log_loss(t_only, y)
    assert abs(corrected[:, 1].mean() - y.mean()) < 0.01  # states the real rate on average
    assert p[:, 1].mean() > 2 * y.mean()  # the weighted model did not


def test_the_offsets_never_reorder_two_answers():
    p, y = _lopsided()
    t, bias = temperature.fit_with_bias(p, y)
    corrected = temperature.scaled(p, t, bias)
    order = np.argsort(p[:, 1], kind="stable")
    assert np.all(np.diff(corrected[order, 1]) >= -1e-12)


def test_the_estimator_keeps_the_uncorrected_models_answers():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(5)
    X = rng.normal(size=(1500, 3))
    y = np.where(X[:, 0] + rng.normal(0, 1, 1500) > 2.0, "yes", "no")  # about 6% yes
    base = LogisticRegression(class_weight="balanced", max_iter=1000)
    wrapped = temperature.TemperatureScaled(base, cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(X, y)
    plain = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
    assert (wrapped.predict(X) == plain.predict(X)).all()  # the balanced weighting still decides
    yes = list(wrapped.classes_).index("yes")
    assert abs(wrapped.predict_proba(X)[:, yes].mean() - (y == "yes").mean()) < 0.02
    assert plain.predict_proba(X)[:, yes].mean() > 2 * (y == "yes").mean()


def test_a_model_saved_before_the_offsets_still_predicts():
    from sklearn.linear_model import LogisticRegression

    X = np.random.default_rng(1).normal(size=(200, 2))
    y = np.where(X[:, 0] > 0, "a", "b")
    old = temperature.TemperatureScaled(LogisticRegression())
    old.estimator_ = LogisticRegression().fit(X, y)
    old.classes_, old.temperature_ = old.estimator_.classes_, 1.3  # no bias_
    assert np.allclose(old.predict_proba(X).sum(axis=1), 1.0)


# --- a train with one model (28 December 2026) ---------------------------------------------------------------------


def test_a_one_model_train_gets_the_check_too(three_classes):
    """The improvement loop's final rebuild trains one model. It returned before the check, so its probabilities
    were never corrected: on AMLB's development tasks its Brier was the uncorrected one on every task."""
    result = modeling.train_candidates(
        three_classes, target_column="outcome", task="classification", model_names=["logistic_regression"],
        include_deep_diagnostics=False,
    )
    check = result["selection"]["temperature"]
    assert result["selection"]["method"] == "only_candidate"
    assert check is not None and check["folds"] >= 2
    assert ((result.get("calibration") or {}).get("method") == "temperature") == check["applied"]


def test_a_one_model_train_applies_it_when_the_check_says_so(three_classes, temperature_helps):
    result = modeling.train_candidates(
        three_classes, target_column="outcome", task="classification", model_names=["logistic_regression"],
        include_deep_diagnostics=False,
    )
    assert result["calibration"]["method"] == "temperature" and result["calibration"]["automatic"] is True
    assert isinstance(next(r for r in result["results"] if r["model"] == "logistic_regression")["pipeline"],
                      temperature.TemperatureScaled)
