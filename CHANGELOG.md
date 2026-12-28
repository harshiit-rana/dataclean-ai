# Changelog

Versions follow [semantic versioning](https://semver.org). The version is set in `backend/app/__init__.py`
(`__version__`, also returned by `GET /health`) and `frontend/package.json`; keep them in step.

## Unreleased

### Added

- **Accounts** (#154, #155, #156; [ADR 0005](docs/decisions/0005-accounts.md)). Email and password sign-in, required
  by default. Every session belongs to one account; anyone else gets "not found". A projects page for everything in
  your account, account settings (name, password, delete), email confirmation and password reset by email over any
  SMTP relay (Brevo tested by configuration only), an admin command for creating accounts and resetting passwords,
  and a way to move a project kept before accounts into an account with its old key.

- **Data health** (#157): completeness, uniqueness, validity and consistency, each traceable to its columns, before
  and after cleaning.
- **Column profiles** (#158): one column over the whole file, with its suspected meaning, values, spread and gaps.
- **Personal data found and masked in prompts** (#159), with a privacy panel saying what the AI provider is sent.
- **Typos found and merged** (#160): a rare spelling a letter away from a much commoner one, merged into it; 127
  typos repaired on the real-error benchmark's hospital file, one correct value damaged across all five.
- **A timeline of the cleaning run** (#161) from the original file to the cleaned one.
- **A weighted ensemble in every plain train** (#145): the candidates combined with weights chosen on their
  out-of-fold predictions, kept only when it beats every simpler model by more than one standard error. On the
  benchmark's development tasks the plain train's mean normalised score rose from 1.279 to 1.524 and its Brier score
  fell from 0.200 to 0.183; better on six of the fourteen tasks, worse on none.
- **Probabilities corrected automatically when it helps** (#146): one temperature, checked on out-of-fold
  predictions; never changes an answer. Many-class results report log loss.
- **Two sample files to try** on the upload page, for anyone without a file to hand.
- **Improve now gets the automatic probability correction**: a train with one model (the improvement loop's final
  rebuild, and so every "Improve" result) returned before the out-of-fold temperature check and kept uncorrected
  probabilities. Development Brier for Improve on kc1 0.1119 to 0.0928, blood-transfusion 0.1778 to 0.1460.
- **Probabilities moved back to the real rates**: the automatic correction now fits one offset per class as well as
  a temperature, undoing what balanced class weights do to the stated probabilities on lopsided targets, without
  changing any answer. Development Brier 0.1809 to 0.1758; kc1 0.1050 to 0.0928.
- **Stronger gradient boosting for numeric targets**: 500 steps of 0.05 with light regularisation and no random
  early-stopping split (which ignored groups and time order). On the regression development tasks the app moved
  from behind FLAML on 5 of 7 to ahead on 3, level on 2.
- **Try it without Redis**: `CHECKPOINTER=memory` keeps session progress in the backend process.
- **Free-tier rate limits are waited out**: a suggestion card refused with a wait of a minute or less waits and
  carries on.
- **JSON uploads** (#169): an array of records or JSON Lines, flattened one level, turned into CSV at upload.
- **A data dictionary** (#166), **file comparison** (#167) and **cleaning recipes** (#168).
- **A workspace** (#164): a sidebar and a dashboard for the signed-in app.
- **Compare fixes before choosing one** (#165): each alternative for a finding run on a copy, side by side.
- **Data contracts** (#162): save what a good file looks like and check new files against it, line by line.
- **Excel uploads** (#163): an .xlsx workbook is turned into CSV at upload, with the same limits.

### Fixed

- A weighted ensemble that scored best in cross-validation was usually handed back to a simpler model within one
  standard error, which did worse on the test rows; it is now kept (regret 1.53% to 0.94% on numeric targets).
- The seed check said an ensemble's fit "has no randomness"; it now says the check was not run for it.

- Run from `backend/` as the local instructions say, the backend did not read the repo's `.env`, so every AI step
  failed for want of a key. It reads the repo's `.env` and then `backend/.env`.
- A provider model that no longer exists is reported as a setting to change (`CLAUDE_MODEL` / `GROQ_MODEL`).

### Changed

- The per-session tokens of 1.0.0 are not used while accounts are on; `ACCOUNTS_REQUIRED=false` brings them back.
  Scripts calling the API must sign in and send the cookie and an `X-Requested-With` header (README, "Session
  access").
- Signing in needs HTTPS or localhost: the cookie is `Secure` outside development.

## 1.0.0 (2026-12-06)

The first release. Everything built so far is described in [STATUS.md](STATUS.md); this is the short version.

### What it does

- **Cleaning with a human in the loop.** Upload a CSV and say what it is for. The app profiles it, ranks the problems
  against your goal and proposes each fix as a card (found, proposed action, reasoning, tradeoff). Nothing changes
  until you approve it; a declined card's reason is recorded verbatim in the audit report.
- **Cleaning towards a model.** Name the column to predict and the checks change: leakage, target problems, split
  readiness, entities that would land on both sides of a split, business rules no statistic can find.
- **Modelling with strict evaluation.** Sealed holdouts, repeated cross-validation, calibration, chance-level
  checks, an improvement loop whose every decision is tested against the held-out answers being flipped
  (`test_evaluation_integrity.py`), and a plain verdict when no model beats guessing.
- **Reuse.** Run history and comparison, applying a session to a new file with a drift check, an exported
  `predict.py` and clean script, PDF and HTML audit reports, and projects kept until you delete them.
- **Running it.** Background workers with resumable jobs; Redis checkpoints that survive restarts; hashed
  per-session and per-project tokens (no user accounts); optional rate, storage and job limits for a hosted
  instance; a development compose file and, new in this release, a production one (`docker-compose.prod.yml`:
  built frontend behind nginx, tokens required). An LLM key (Anthropic or Groq) is needed for the profiling and
  explanation agents; none is needed to start the app.

### Fixed just before release

- The backend could fail to start on an empty Redis when the worker created the checkpoint index first (#141).

### Known limits

- **No TLS.** The production setup serves plain HTTP on one port. Put an HTTPS reverse proxy in front before it faces
  the internet (README, "Hosting it for other people").
- **No user accounts.** Access is by per-session and per-project tokens (#102). Lose the token and the project is
  unreachable.
- **Probabilities on many-class data with rare classes can be poor.** On the MIC task the app's log loss is worse
  than predicting the class shares, because class weights trade calibration for rare-class recall (#140). The app
  says so when it happens.
- **Not the most accurate AutoML.** On the TabArena tasks it is level with a tuned random forest and behind FLAML
  (median relative error 1.015 against FLAML's 1.036; docs/benchmarks/README.md). Gradient-boosting libraries and
  deep learning are deferred (#52).
- **Accessibility not checked with a screen reader.** Automated axe and contrast checks and a keyboard-only
  walkthrough were done (#101, docs/accessibility/keyboard-audit.md); the NVDA/VoiceOver walkthrough has not (#121).
- **The upgrade to React Router 7 was checked with automated tests and by loading every page without a backend**, not
  yet by clicking through a whole session with real data.
- **Only CSV files.** Excel upload is deferred.
