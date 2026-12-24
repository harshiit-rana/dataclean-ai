# 0003. What a model family must meet to join the registry

- **Status:** Accepted as written by the owner, 16 October 2026 (issue #52). Extra Trees (#53) is built first;
  #56 (stacking) follows under the same evidence rule. The owner's two conditions are under "Deep learning later"
  and "Dependencies" below.
- **Context:** `modeling.MODELS` holds six `ModelSpec`s, three for each kind of target. Requests to add
  algorithms (XGBoost, LightGBM, CatBoost, SVM, k-NN, Naive Bayes, neural networks) will keep coming. Without
  written criteria each is argued from scratch, and a registry grows for appearance rather than benefit. Each
  family added also makes every comparison longer and, until #35 is settled, raises the AUC bar the verdict
  demands (it rises with the number of candidates), so a family has a price even when it costs nothing to write.

## The bar

A new family joins the registry only if **all** of these hold. They are ordered so that the cheap ones to check
come first.

1. **It is an estimator the pipeline can hold.** A scikit-learn-compatible class that fits on the pipeline's
   inputs (scaled numbers and one-hot categories, blanks already filled), takes string class labels, and gives
   `predict_proba` for a classifier. No special data path.
2. **It reproduces from the exported script.** A `ModelSpec` is `(module, class, params)`, and the script is
   written from those three values. The family must pass `test_every_registered_model_exports_valid_python` and
   the export subprocess test that reproduces the metrics. The dependencies it needs are scikit-learn and pandas
   only, or an explicit dependency decision (see below).
3. **It is reproducible.** A fixed `random_state` gives the same fit, or the family is marked `seeded` so the seed
   check applies to it. A fit that differs between runs for no stated reason cannot be compared fold by fold.
4. **It respects the folds.** It does no internal cross-validation or shuffling of its own that ignores the grouped
   or date-ordered folds the run uses, or if it does (as scikit-learn's `TargetEncoder` does) the interaction is
   written down and tested. A family that quietly leaks across entities or time is worse than no family.
5. **It is affordable.** A fit on 20,000 rows is within a small multiple of the existing families, it has a
   `cost_weight` set from a timing against logistic regression (so the processing limit sees it correctly), and a
   `complexity_rank` (so the one-standard-error rule knows which of two tied models is simpler).
6. **It has a small, curated search space.** A handful of parameters that move a score on tabular data of this size,
   at most a few hundred combinations. A huge grid over a few hundred rows finds the fold's quirk, not a better
   model.
7. **It can be explained, or says it cannot.** Either `feature_importance` works on it, or its spec declares
   `explains_features=False` and the card says so. A misleading ranking is worse than none.
8. **It earns its place on evidence.** Under the existing fold-based comparison on the reference set of tabular files
   (the performance-benchmark issue, once it exists; the project's sample files until then), it wins or ties within
   one standard error often enough to matter, or it brings a different bias that the existing families lack, and it
   does so *after* the verdict's candidate correction is counted. "It is popular" and "other tools have it" are not
   evidence.

## Dependencies

A family that needs a new package is a dependency decision before it is a model decision: licence, install size,
wheels on every platform the app runs on, and whether its results are stable across the library's versions (a
reproducibility promise the export makes on the user's behalf). The default answer is no, and it is revisited with
the benchmark in hand, not before. The owner's words: no dependencies without a clear reason.

## Decisions under these criteria

| Candidate | Decision | Why |
| --- | --- | --- |
| **Extra Trees** (`ExtraTreesClassifier`/`Regressor`) | **Accepted** (#53), built 16 October 2026 | In scikit-learn, so no dependency; same shape as the random forest (criteria 1 to 4, 6, 7 follow from it); placed after the forests in registry order. Criteria 5 and 8 as measured when it was built, below. |

**Extra Trees as measured (#53).** Fit time at 20,000 rows: 0.8 to 0.95 of the random forest's (cost weight 35
against the forest's 40). Fold-based comparison (cross-validated, all four families of the task, the app's own
`train_candidates`):

| File / target | Linear | Random forest | Extra trees | Gradient boosting |
| --- | --- | --- | --- | --- |
| subscription_churn / churned (AUC) | **0.795** ± 0.027 | 0.754 ± 0.033 | 0.735 ± 0.024 | 0.725 ± 0.036 |
| retail_orders / returned (AUC; no signal) | 0.463 ± 0.055 | 0.404 ± 0.052 | 0.445 ± 0.067 | 0.473 ± 0.072 |
| retail_orders / order_total (R²) | 0.884 ± 0.016 | 0.988 ± 0.004 | **0.990** ± 0.003 | 0.989 ± 0.005 |
| synthetic, 3,000 rows / outcome (AUC) | **0.857** ± 0.023 | 0.843 ± 0.022 | 0.817 ± 0.027 | 0.835 ± 0.023 |

On these four files it was chosen once (the regression, where it ties the forest and boosting within the fold
spread, with the smallest spread) and was weaker than the forest on both classification files with a signal. That is
thin evidence for criterion 8: cheaper than the forest, not shown to be better. It is kept because the owner decided
to build it first; the reference benchmark set, when it exists, is where it should be re-judged, and taking it out is
one registry entry.
| **LightGBM** | **Measured, not kept** (#144, 24 December 2026) | Built as a registry family with a search space and export support, and measured on the 14 development tasks (2 folds). In the plain train it changed 1 of 14 tasks (churn, for the worse). Fitted plainly it was level with scikit-learn's boosting (normalised mean 0.98 against 0.78, median 0.994 against 0.987) and behind the random forest. Inside the weighted ensemble (#145) it moved the mean from 1.524 to 1.526: slightly better on 6 tasks, worse on 1, not told apart from noise. A new dependency and an extra install line in every exported script are not earned by that. It stays in the accuracy benchmark as a reference system. |
| **XGBoost, CatBoost** | **Deferred** | The same family as LightGBM and `HistGradientBoosting*`; on these tasks a second booster added nothing measurable inside the ensemble, so a third has the same bar to clear. CatBoost's case is categorical columns; revisit with a benchmark where categorical inputs dominate. |
| **SVM** | **Not planned** | Slow to fit as rows grow (fails criterion 5 at 20,000 rows), needs scaling and a kernel choice that the curated search would have to carry, and gives probabilities only through an extra calibration step; a poor fit for the app's one-click comparison. |
| **k-NN** | **Not planned** | Its cost sits in prediction, which the app does for every scored row; it is sensitive to scaling and to many inputs; it stores the training data in the exported model, which is a data-handling cost the others do not carry. |
| **Naive Bayes** | **Not planned** | Its independence assumption makes it a weaker version of what logistic regression already gives, with probabilities that are usually badly calibrated. |
| **Neural networks** | **Deferred** | The tabular evidence for them over boosted trees is weak at this scale, they are hard to reproduce and explain, and they need the background jobs and durable storage of #102. See "Deep learning later". |

## Deep learning later

Deferring neural networks is not abandoning deep learning (owner, 16 October 2026). It means no neural-network family
joins this registry until its training, reproducibility, resource limits, export behaviour and evaluation are ready.
A dedicated deep-learning engine can be introduced later, alongside the registry, without weakening these criteria: it
is held to the same reproducibility, validation and evaluation standards (fold-based comparison, the verdict and its
noise bar, the sealed holdout, a reproducible export or an explicit statement that there is none). The registry stays
extensible for that: a family is a `ModelSpec` and a search space, and nothing in the comparison, the verdict or the
export assumes the six families that exist today.

## What would change this

- A benchmark set showing a deferred family beating the incumbents by more than the fold spread on real files.
- A decision on #35 that stops the verdict's bar from rising with the candidate count, which lowers the price of each
  family.
- The owner wanting the registry larger for a reason other than accuracy (familiarity, a customer's request). That is
  a legitimate reason, and it should be written here as one rather than argued as a benefit.
