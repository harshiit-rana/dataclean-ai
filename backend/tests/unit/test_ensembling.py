"""The weighted ensemble chosen on out-of-fold predictions (#145)."""

from __future__ import annotations

import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from app.services import ensembling, model_export, modeling, tuning
from app.services.ensembling import FoldPredictions

CLASSES = ("no", "yes")


def _folds(values: np.ndarray, splits: int = 5, classes=CLASSES) -> list[FoldPredictions]:
    rows = np.array_split(np.arange(len(values)), splits)
    return [FoldPredictions(r, values[r], classes) for r in rows]


def _proba(p_yes: np.ndarray) -> np.ndarray:
    return np.column_stack([1 - p_yes, p_yes])


class TestGreedySelection:
    def test_two_models_that_err_differently_are_combined(self):
        rng = np.random.default_rng(0)
        y = np.where(rng.random(600) < 0.5, "yes", "no")
        truth = (y == "yes").astype(float)
        # Each sees the answer through its own independent noise: averaging cancels some of it.
        a = np.clip(truth * 0.6 + 0.2 + rng.normal(0, 0.3, 600), 0.01, 0.99)
        b = np.clip(truth * 0.6 + 0.2 + rng.normal(0, 0.3, 600), 0.01, 0.99)
        weights = ensembling.greedy_weights({"a": _proba(a), "b": _proba(b)}, y, "roc_auc", CLASSES)
        assert set(weights) == {"a", "b"} and abs(sum(weights.values()) - 1) < 1e-9

    def test_a_useless_model_gets_no_weight(self):
        rng = np.random.default_rng(1)
        y = np.where(rng.random(500) < 0.5, "yes", "no")
        good = np.clip((y == "yes") * 0.7 + 0.15 + rng.normal(0, 0.1, 500), 0.01, 0.99)
        noise = rng.random(500)
        weights = ensembling.greedy_weights({"good": _proba(good), "noise": _proba(noise)}, y, "roc_auc", CLASSES)
        assert weights == {"good": 1.0}


class TestCrossValidatedScore:
    def test_each_folds_weights_are_chosen_without_that_fold(self, monkeypatch):
        """The score of fold k must not depend on fold k's answers through the weights."""
        rng = np.random.default_rng(2)
        y = np.where(rng.random(500) < 0.5, "yes", "no")
        a = _folds(_proba(rng.random(500)))
        b = _folds(_proba(rng.random(500)))
        real = ensembling.greedy_weights
        calls: list[int] = []

        def counting(predictions, y_true, metric, classes, iterations=ensembling.ITERATIONS):
            calls.append(len(y_true))
            return real(predictions, y_true, metric, classes, iterations)

        monkeypatch.setattr(ensembling, "greedy_weights", counting)
        found = ensembling.cross_validated({"a": a, "b": b}, y, "roc_auc")
        assert found is not None and len(found.fold_scores) == 5
        # Five fold choices on the other four folds (400 rows each), then one on all 500 for the final weights.
        assert calls == [400] * 5 + [500]

    def test_candidates_on_different_folds_are_not_combined(self):
        y = np.array(["yes", "no"] * 50)
        a = _folds(_proba(np.full(100, 0.5)))
        b = _folds(_proba(np.full(100, 0.5)), splits=4)
        assert ensembling.cross_validated({"a": a, "b": b}, y, "roc_auc") is None

    def test_one_candidate_is_not_an_ensemble(self):
        y = np.array(["yes", "no"] * 50)
        assert ensembling.cross_validated({"a": _folds(_proba(np.full(100, 0.5)))}, y, "roc_auc") is None

    @pytest.mark.parametrize("metric", ["neg_log_loss", "accuracy"])
    def test_many_classes(self, metric):
        rng = np.random.default_rng(3)
        classes = ("a", "b", "c")
        y = rng.choice(classes, 300)
        def model():
            p = rng.random((300, 3)) + np.eye(3)[[classes.index(v) for v in y]] * 1.5
            return p / p.sum(axis=1, keepdims=True)
        found = ensembling.cross_validated({"m1": _folds(model(), classes=classes), "m2": _folds(model(), classes=classes)}, y, metric)
        assert found is not None and found.score == pytest.approx(np.mean(found.fold_scores), abs=1e-4)

    def test_regression(self):
        rng = np.random.default_rng(4)
        y = rng.normal(0, 1, 300)
        a = _folds(y + rng.normal(0, 0.5, 300), classes=None)
        b = _folds(y + rng.normal(0, 0.5, 300), classes=None)
        found = ensembling.cross_validated({"a": a, "b": b}, y, "r2")
        assert found is not None and set(found.weights) == {"a", "b"}


class TestScoringKeepsTheSameFolds:
    def test_fold_scores_match_cross_val_score_exactly(self, learnable_frame):
        X, y = learnable_frame.drop(columns="outcome"), learnable_frame["outcome"]
        build = lambda: modeling.build_pipeline("logistic_regression", ["a", "b", "noise"], [])  # noqa: E731
        plain = tuning.score_config(build, X, y, "classification")
        kept = tuning.score_config(build, X, y, "classification", keep_predictions=True)
        assert kept.fold_scores == plain.fold_scores and kept.score == plain.score
        assert len(kept.predictions) == len(plain.fold_scores)


@pytest.fixture
def learnable_frame() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    n = 400
    a, b = rng.normal(0, 1, n), rng.normal(0, 1, n)
    probability = 1 / (1 + np.exp(-(2.0 * a * b + 0.8 * a)))
    return pd.DataFrame({"a": a, "b": b, "noise": rng.normal(0, 1, n), "outcome": np.where(rng.random(n) < probability, "yes", "no")})


MODELS = ["logistic_regression", "random_forest_classifier", "extra_trees_classifier"]


def _train(df, **kwargs):
    return modeling.train_candidates(
        df, target_column="outcome", task="classification", model_names=MODELS, include_deep_diagnostics=False, **kwargs
    )


@pytest.fixture
def ensemble_always_wins(monkeypatch):
    """The comparison forced to keep the ensemble whenever there is one, to exercise the path where it wins."""
    real = modeling.one_standard_error_choice

    def prefer(scores):
        pick = real(scores)
        name = modeling.ENSEMBLE_FOR_TASK["classification"]
        if name in scores:
            return {**pick, "chosen": name, "highest_scorer": name, "rule": "highest_score"}
        return pick

    monkeypatch.setattr(modeling, "one_standard_error_choice", prefer)


class TestTheKeptEnsemble:
    def test_it_is_fitted_with_its_weights_and_reported(self, learnable_frame, ensemble_always_wins):
        result = _train(learnable_frame)
        assert result["best_model"] == "soft_voting_classifier"
        note = result["selection"]["ensemble"]
        assert note["kept"] is True and len(note["members"]) >= 2
        chosen = next(r for r in result["results"] if r["model"] == "soft_voting_classifier")
        assert chosen["tuned_params"]["weights"] == [m["weight"] for m in note["members"]]
        assert chosen["metrics"]["roc_auc"] > 0.5

    def test_flipping_every_test_answer_changes_no_decision(self, learnable_frame, ensemble_always_wins, monkeypatch):
        honest = _train(learnable_frame)
        real_split = modeling.split_data

        def flipped(*args, **kwargs):
            X_train, X_test, y_train, y_test = real_split(*args, **kwargs)
            return X_train, X_test, y_train, y_test.map({"yes": "no", "no": "yes"})

        monkeypatch.setattr(modeling, "split_data", flipped)
        rigged = _train(learnable_frame)
        assert rigged["selection"]["ensemble"] == honest["selection"]["ensemble"]
        assert rigged["best_model"] == honest["best_model"]
        honest_auc = next(r for r in honest["results"] if r["model"] == honest["best_model"])["metrics"]["roc_auc"]
        rigged_auc = next(r for r in rigged["results"] if r["model"] == rigged["best_model"])["metrics"]["roc_auc"]
        assert rigged_auc < 0.5 < honest_auc  # the report moved, so the flip did something

    def test_the_exported_script_reproduces_it(self, learnable_frame, ensemble_always_wins, tmp_path):
        result = _train(learnable_frame)
        script = model_export.build_training_script(result, file_name="data.csv")
        assert "VotingClassifier" in script and "weights=" in script
        learnable_frame.to_csv(tmp_path / "data.csv", index=False)
        (tmp_path / "train_model.py").write_text(script, encoding="utf-8")
        done = subprocess.run([sys.executable, "train_model.py", "data.csv"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr
        reported = next(r for r in result["results"] if r["model"] == result["best_model"])["metrics"]["accuracy"]
        assert float(re.search(r"Accuracy:\s+([0-9.]+)", done.stdout).group(1)) == pytest.approx(reported, abs=1e-4)


def test_the_model_card_says_how_much_each_member_counts(learnable_frame, ensemble_always_wins):
    from app.services.model_card import build_model_card

    result = _train(learnable_frame)
    card = build_model_card(session_id="s", file_name="f.csv", result=result, summary="A.", interpretation="B.")
    assert re.search(r"\| Model chosen \| Ensemble \(combining [a-z ]+ \d+%(, [a-z ]+ \d+%)* and [a-z ]+ \d+%\) \|", card)
