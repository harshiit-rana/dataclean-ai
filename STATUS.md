# DataClean AI — what this is, what's built, what's next

Last updated: 14 October 2026 · 72 commits · 980 backend tests, 211 frontend tests

---

## What the project is

An open-source tool for the gap between *"I have a messy CSV"* and *"I have a model I can
defend."*

You upload a CSV and say what you're trying to do with it — including, if you know it, the
column you're ultimately trying to predict. The tool profiles the file, explains what's wrong
with it in plain English, and proposes a fix for each problem. **You approve or reject every
fix individually.** Only what you approved runs. Then, if the cleaned data can support it, it
builds a model, tells you honestly whether that model is worth anything, and hands you a
script that reproduces it.

Two things make it different from a cleaning script with an LLM bolted on:

**Nothing happens without your say-so.** The AI proposes; you decide. Each suggestion arrives
as a card with four parts — what was found, what it proposes, why, and what the tradeoff is.
When you decline one, your reason is recorded verbatim and printed in the audit report,
attributed to you, never paraphrased and never sent back to the model.

**The app is allowed to say no.** This is the thread running through everything. It will tell
you the data can't support the model you asked for. It will tell you the model it just built
learned nothing. It will tell you your accuracy target is out of reach and that the problem is
your columns, not your settings. A tool that always hands back a confident answer is less
useful than one that can say it hasn't got one.

---

## Architecture

| Layer | Choice | Why |
| --- | --- | --- |
| Orchestration | LangGraph `StateGraph` with a native `interrupt()` at human approval | The pause for approval *is* the workflow, not an afterthought |
| Persistence | Redis 8 via `AsyncRedisSaver`, appendonly, named volume | A session survives a container restart mid-review |
| API | FastAPI, POST-based SSE for streaming | Cards stream as they're written; `EventSource` can't POST |
| Frontend | React 18 + Vite + Tailwind + Recharts | — |
| LLM | Anthropic or Groq, one config switch | Groq is far cheaper; Anthropic is better verified for structured output |
| Deploy | Docker Compose, three services | Clone → `docker compose up` → working instance |

**Roughly 15,500 lines of backend, 8,400 of frontend, 12,400 of backend tests** (comments and
blank lines counted).

Two architectural decisions worth knowing about:

- **Graph state is JSON-native.** `GraphState` holds `list[dict]`, not nested Pydantic models,
  because nested models get serialised into checkpoint envelopes that don't reliably
  reconstruct — which breaks resuming a session.
- **The LLM never writes code.** It *selects* an operation from a fixed registry of 18 and
  supplies parameters. Nothing calls `exec`. This is why there's no sandbox: there's nothing
  to sandbox.

---

## What's built

### The cleaning path

**Upload and goal.** CSV, Excel (.xlsx, #163) or JSON (records or JSON Lines, #169) up to 50 MB, the latter two turned into CSV at upload; non-UTF-8 detected and converted. You state your use
case, what the cleaned data should look like, which columns matter most, how aggressive to be
— and optionally the column you're predicting.

**Profiling.** Seven issue types detected: missing values, duplicates, outliers (IQR),
type mismatches, inconsistent formats, stray whitespace, high cardinality. Ranked by relevance to your stated
goal.

**Data health (#157).** Four measured parts, each a plain share with its formula: completeness, uniqueness, validity
(values that read as their column's number or date type; a column with no single type is said, not counted valid) and
consistency (stray spaces, minority spellings, minority date formats). The overall score is their unweighted mean and
is never shown alone; each part lists the columns behind it. Before and after on the clean page. `data_health.py`,
`GET /api/quality/{id}`.

**Column profiles (#158).** One column over the whole file: suspected meaning (identifier, date, time, yes/no, URL,
money, percentage, number, category, free text, or a personal kind), said as a guess with its reason; top values;
spread and histogram for numbers; and whether its gaps cluster in one stretch of rows. `column_profiles.py`,
`GET /api/columns/{id}` and `/profile?column=`.

**Personal data (#159).** Columns that look personal are found before any prompt (email, phone, card with Luhn, IBAN
with mod-97, IP, US SSN by value; names, addresses, birth dates, IDs by header). Issues on them are tagged and both
prompt builders mask the values they quote; the stored issue keeps them for the fix. A privacy panel on the review page
lists the columns and what the provider is sent, from the server's settings. `sensitive_data.py`,
`GET /api/privacy/{id}`, `MASK_SENSITIVE_VALUES`.

**Probabilities corrected when it helps (#146).** With no calibration asked for, a classification train checks one
temperature on the chosen model's out-of-fold probabilities (fitted on all folds but one, scored on that one) and
applies it when log loss falls by at least 1% on two folds in three, not on a date split. The app's own estimator
(`temperature.TemperatureScaled`), copied into the exported script; the results page says it was done and why. Many-
class results now report log loss. Accuracy cannot move: one temperature never changes the answer a row is given.

**Workspace (#164).** `AppShell` and `AppSidebar` for every page except the landing and sign-in pages; a dashboard
at `/app` (`DashboardPage`) with recent projects (the server's list with accounts, this browser's kept projects
without); sign-in lands there.

**What-if (#165).** `whatif.py`, `GET /api/whatif/{id}?column=&issue_type=`: each alternative for missing values or
outliers run on a copy, with rows kept, values changed, summary before and after, a shared-bin histogram and, with a
target, the rows kept per answer. The resume payload carries `chosen_fixes`; the cleaning step swaps the card's fix
only for one on `whatif.alternatives_for` its finding, numeric ones only on numbers, and no fill on the target.

**Data dictionary (#166).** `data_dictionary.py`, `GET /api/dictionary/{id}?format=json|md|csv`: column profiles,
the personal-data scan and the action log, per column; CSV cells that look like formulas are quoted.

**Comparing files (#167).** `file_compare.py`, `POST /api/compare/{id}` (against the original or the cleaned file):
matched on a key column (named, or the first identifier in both, never blank or repeated), else whole rows; values
compared as trimmed text, so 10 and 10.0 are the same.

**Recipes (#168).** `routes_recipes.py`, table `recipes` in the accounts database (cascades with the user): steps
frozen by `replay.freeze` from a session the user owns, run with `replay.apply` on an uploaded file; the cleaned CSV
and the step reports come back, nothing is stored.

**Data contracts (#162).** `contracts.py`, `routes_contracts.py`: a contract built from the session's file as it
stands (types, blanks, ranges, dates, allowed values up to 50, uniqueness, the approved business rules), saved as
`contract.json` in the session folder; a new CSV or .xlsx checked against it line by line, failed (breaks outright) or
changed (moved, may be fine), with counts and spreadsheet row numbers. Card on the export page; JSON download.

**The run as a timeline (#161).** The clean page shows the applied steps in order, original to cleaned, with the
change each made to rows, gaps and distinct values, built from the action log.

**Suggestion cards.** One per issue, written by the LLM and streamed token by token. Found /
Proposed action / Reasoning / Tradeoff. Goal-aware — a card for a churn model reads differently
from the same issue in a reporting dataset.

Two things the cards used to get wrong, both the profiler's fault rather than the model's: every
casing issue was described with the same canned pair (*"e.g. 'USA' vs 'usa'"*), which the LLM
dutifully quoted on a card about plan tiers; and outlier cards quoted the detection fences as if
they were the data — *"between -19.32 and 63.15"* for monthly spend. The issue description now
carries the real colliding spellings from the column, and outliers are described by the values
found (*"1 unusually high value (the largest is 250.00), while the other 8 sit between 10.00 and
13.00"*), never by the threshold that found them.

Stray spaces are a seventh kind of problem. The churn sample's `plan` column held `' basic '`
beside `basic`, `Basic` and `BASIC`; the casing check caught the capitals, and lower-casing them
left `' basic '` and `basic` as two unrelated categories. The card now says what fixing it buys:
*"Trimming them merges 12 different spellings into 9, and ignoring capitals as well leaves 3."*

**Capitals are fixed by merging spellings, not by re-casing the column (#129).** The capitals finding used to lead
to `standardize_case`, which rewrites every value in the column in one case. On real files that damages what was
right: title case turns `18th Street Brewery` into `18Th Street Brewery` and `Episode IV` into `Episode Iv`, and
lower case turns `ENG` into `eng`. The real-error benchmark (#127) counted 2,271 correct movie names, 259 brewery
names and about 700 journal titles and abbreviations overwritten that way. A new operation, `unify_case_variants`,
merges only the spellings that differ in capitals, each into its commonest spelling, and leaves every other value as
written; the cards recommend it, and `standardize_case` stays for a column of free words. Which spelling won is
learned from the session's file and replayed on new files (so a new file's `Plus` becomes the `plus` the model was
trained on), written into `clean.py` as a `replace` table, and shown on the Apply page.

**Typos merged into the spelling they are typos of (#160).** A rare spelling (at most 3 times) one edit from one at
least ten times commoner, both 6 letters or more with no digits (two edits only from 10 letters; lists compared item
by item; a spelling equally close to two others left alone) is a finding of its own, fixed by `merge_typo_variants`,
which replaces only those spellings, learned from the session's file and replayed as that table on new files and in
`clean.py`. On the real-error benchmark it found and repaired 127 of hospital's typos (detection recall 0.18 to 0.43)
and damaged one correct value in all five files (`Cortland` to `Portland`).

**Times of day are not dates (#130).** pandas reads `7:16 a.m.` as 7:16 today, so a column of times parsed as dates:
the profiler called it dates in mixed formats, and `standardize_dates` rewrote every value as today's date, erasing
the times. The flights file in the real-error benchmark lost 4,583 correct times that way. A column where nine in ten
parsed values fall on today's date is now treated as times: the date checks leave it alone, and `standardize_dates`
and `cast_to_datetime` refuse it with a reason instead of inventing dates.

**Approval, then execution.** The graph pauses at `human_approval` and checkpoints to Redis.
Your decisions resume it. Nineteen whitelisted operations do the work. Your original file is
never modified — there's a test asserting it's byte-identical after a run.

**Undo.** Any applied fix can be reversed. The action log is rewritten in place and the audit
report regenerated.

**Conversational cleaning.** A plain-English box: *"drop rows where salary is under 30000"*,
*"remove the duplicate rows"*. Same whitelist, same audit trail.

**Audit report.** Markdown and PDF. Every change with before/after statistics, every declined
change with your reason verbatim, every issue found. Bundled into a zip with the cleaned CSV.

### Cleaning towards a model

Naming a target column changes what the tool does, not just how it words things:

- **Leakage detection.** Columns that predict the target too well to be legitimate — including
  *missingness* leakage, where the fact a value is blank gives the answer away. Normalised
  mutual information with a deliberately high threshold, because a warning that fires on
  ordinary correlation teaches people to ignore it.
- **Target safety, enforced in code.** A fix that would impute the column you're predicting is
  impossible, not discouraged. The guard runs when the card is *built*, so you approve the
  corrected operation — substituting it silently at execution time would make approval
  meaningless.
- **Readiness verdict.** Ready / usable-with-caveats / blocked, recomputed from the file as it
  currently stands, so it stays correct after an undo or a chat edit.
- **Contradictory labels.** Rows with identical inputs and different answers. No statistical
  check finds these and no model survives them — they're a hard ceiling on accuracy.
- **Repeated entities, and the split that fixes them.** A column whose values recur across
  rows means a random split can put the same customer in both training and test, so the model
  scores well by recognising the customer rather than learning the pattern. The app detected
  this for a long time and could only advise treating the numbers as optimistic; it now offers
  a grouped split on exactly the columns it flags. Grouping is applied all the way down --
  `GroupShuffleSplit` for train/test, `GroupKFold` for cross-validation and for every fold the
  improvement loop searches on, and the grouping column withheld from the inputs. Missing any
  one of those just moves the leak.

  On a test file with **no learnable pattern at all** -- the label a coin flip per customer,
  one column a per-customer constant -- a random split reports AUC 0.63 and calls it
  *"marginal"*. The grouped split reports 0.50 and says *no better than guessing*. The old
  behaviour invented a signal out of nothing.

### Business rules

Everything else in the app reasons from the distribution of the data, which makes it
structurally blind to the largest category of real-world error. `age = -5` is not an outlier,
it is impossible. A 150% discount sits comfortably inside the interquartile range of a column
that runs 0 to 200 because half the rows are wrong. A delivery date before its order date is
two perfectly ordinary dates. The IQR check will flag a legitimate premium salary and walk
straight past all three.

Four kinds of rule: a floor and/or ceiling on a column, one column ordered against another
(dates or numbers), and `price * quantity == total` with a tolerance — relative *and* absolute,
because money is rounded and an exact comparison fires on nearly every row of every real file.

**A rule is data, never code.** A frozen dataclass and a match statement; no `eval`, no
expression strings. Rules arrive from proposals, saved sessions and API requests — all
untrusted input, and untrusted input that can express arbitrary computation is a hole no
amount of validation closes. The same reasoning that keeps the cleaning path on a whitelist.

**The app proposes; nothing applies itself.** Proposals are guesses from column names and
values, each carrying the evidence behind it — not *"we think age can't be negative"* but
*"age holds 3 negative values"*. They are also filtered to rules that would find something in
this file, because a list padded with plausible rules that catch nothing is how people learn
to approve without reading. On clean data it proposes nothing at all. `balance`, `profit` and
`margin` are left alone, which is why the non-negative list is a list of known-safe words
rather than a guess at what sounds quantity-like.

Rule findings are `Check`s, so the provenance panel, the readiness summary and the audit report
picked them up for free — that was the point of doing provenance first. They run outside the
target-dependent block, because a broken rule is a fact about the data rather than about a
model, and a session that never named a target still needs to hear it.

A violation is a finding, never a fix. It doesn't block a model and nothing is dropped: which
rows are wrong, and whether the rule itself is the error, is a decision. Past 30% of rows the
app says so outright — a constraint a third of the data disagrees with was probably mis-stated.

### Decision provenance

Every verdict shows its working. "Ready" is a claim about what *isn't* wrong, and a reader
can't confirm that by looking at the data — so each check records what it concluded, the
numbers behind it, and what would change the answer.

Three outcomes matter, not two. **Passed** and **failed** are obvious; the one that earns this
its place is **not_run**, with the reason. `assess_readiness` used to return early when the
target was missing, so six later checks silently never happened and the report was
indistinguishable from one where they had all passed. Now nothing returns early: a check that
can't run records what stopped it.

Deliberately a flat list with a few "blocked by" edges rather than a graph — the checks aren't
causally chained, they're independent conditions that all have to hold, and arrows between them
would encode a dependency that mostly isn't there.

Nothing is stored. It's derived on every read, the same as the verdict it explains, because the
moment evidence is persisted an undo turns it into a lie. `blockers` and `warnings` are now
derived views over the checks, so a new check reaches the summary, the panel and the audit
report for free. The panel leads with what failed or couldn't run and collapses the passes
behind a count — twelve green ticks on open is compliance theatre.

### The model path

**Plan first.** The decisions that matter happen before any fitting — which columns are
inputs, how the data splits, what gets tried. Leaky columns and row identifiers arrive
pre-unticked with the reason attached. A time-based split is offered when there are dates,
because a random split lets a model learn from the future to predict the past.

**A grouped split can be on more than one column.** Some entities are named by several columns
together (a store within a region, a patient at a site), and grouping on either alone puts the same
entity on both sides. The plan form now builds a key a column at a time (the entity-shaped columns
first, but any column can be added, up to five), the request carries `group_columns`, and the rows with
the same combination of values stay on one side of every split and every fold. Every column in the key
is withheld from the inputs, a blank in any of them is refused with the column named, the answer
itself cannot be part of the key, and a single-column request behaves exactly as it always did (a
test checks identical metrics). The key is a column named after its parts ("store + region") so the
result, the card and the error messages read naturally, `split.group_columns` lists the parts, a sealed
holdout is re-split from them when it is opened, and the exported script copies the app's key function
so it builds exactly the same groups. A composite key is a departure from a single-column
recommendation, and is recorded as one.

**A date split can leave a gap.** When the answer is defined over a future window ("cancelled within
30 days"), a row just before the cut has an answer partly decided by what happens in the test period,
so a model trained on it has been shown something about that period. The plan offers an optional gap in
days for a date split: training stops at least that long before the first test row, at the train/test
cut and inside every forward-in-time fold (model choice, tuning, the improvement loop, the cut-off,
calibration, the cross-validated spread, the learning curve), the rows inside it are dropped and
counted on the result, the card says how many, `train_model.py` reproduces it (and the same gap in a
calibrated model's folds), and it is part of the test-set ledger's key only when there is one. A gap
longer than the data leaves nothing to train on and is refused with the numbers. With a sealed holdout
the gap sits between training and development, which is what keeps the sealed rows' later period safe.

**The way to split is recommended, with the reason, and can be overruled.** The form used to default
to a random split even when the app had already found a column repeating across rows or a clear time
order, and anyone who does not know what splitting means took the default and got a score the model
could not repeat. The plan now carries a recommendation in three rules, in order. A column that looks
like one entity repeating (the readiness panel's own test, not re-tuned) gets a grouped split on the
most repeated one, with the evidence ("'customer_id' repeats in 1,180 of 1,218 rows ... a random split
would put the same customer_id on both sides"); a name that does not look like an identifier gets a
medium confidence and a caution that a category such as a region should not be grouped on. Otherwise a
date column that is not a date of birth or a deadline, together with either a goal stated in terms of
the future ("forecast", "next month") or an answer that drifts between the earliest and latest third of
the rows (a chi-square or Welch test, with an effect-size floor, read only from the training rows of
the default split), gets a split by date. Otherwise a random split, stratified for a classification,
because "no repeated entities or time order found". The form pre-selects it and shows the reasons and
the confidence; choosing differently is allowed, said on the form, and recorded on the run
(`split.overridden`, and `split_overridden` in the history), judged on the server from the split the
run actually used.

**How much to hold back is chosen from the file, not fixed at a fifth.** A fifth of 150 labelled rows
is 30 test rows, exactly the least a verdict can be given on, and at a 10% positive rate three
positives, so "not enough test data" was the answer by construction; on 200,000 rows a fifth is forty
thousand rows taken from training for nothing. The plan now recommends a fraction between 10% and 30%
from the number of labelled rows and, for two answers, how many carry the rarer one: enough that the
test rows meet the verdict's own bars (30 rows, and 10 of the rarer answer) with a little headroom,
less for larger files, with the reason in a sentence ("Raised to 30%: 20% would leave about 8 of the
rarer answer to test on, and at least 10 are needed..."). The form pre-fills it and shows what was
chosen if the user overrides it; the fraction is recorded in the split's definition, so it is part of
the test-set ledger's key and the run history, and `train_model.py` cuts the same rows. When no
fraction works (too few labelled rows to judge on and train on at once) the plan says so in an amber
box and the readiness panel carries a warning before anything is trained. The recommendation is a
function of the counts only, never of which rows end up held back. A sealed holdout keeps its fixed
70 / 15 / 15 parts and ignores it.

**Training.** Eight models across classification and regression: for each, a linear model, a random forest,
extra trees (#53, added under the registry criteria) and gradient boosting. All preprocessing lives *inside*
the sklearn `Pipeline`, so `fit` sees only the training fold — there's a test asserting the
fitted imputer's median came from training rows alone.

**An honest verdict.** A model that learned nothing still reports 70% accuracy on a 70/30
target. So results are judged against what luck alone could produce on a test set of that size,
and against always guessing the same answer. On data with no signal, 23 of 25 runs are
correctly flagged and none are called useful.

A target with more than two answers is judged on a chance-adjusted AUC too. It used to compare accuracy
with the commonest answer plus a binomial margin, which ignores how well the model ranks every answer.
Results now report the macro one-vs-rest AUC (`roc_auc_ovr_macro`, left out when an answer is missing
from the test rows or the model gives no probabilities), and the verdict compares it with what luck
reaches on this many test rows, read off the data by shuffling the test answers (no refits; the
probabilities stay put, so any skill is destroyed and the class counts are kept) and taking the tail the
multiple-candidates correction asks for. The accuracy against the baseline stays as a second line, and
a result without the AUC falls back to the accuracy rule and says why. Measured: on four-answer noise with
48 test rows, 23 of 25 runs with two candidates are called guessing and none useful (the old accuracy rule
got 24 of 25 with one, so noise is no better and no worse); on a weak but real signal the old rule called
20 of 20 files "no better than guessing" and the new one finds all of them (marginal or useful). Two
answers are untouched.

A regression is judged the same way. It used to be fixed R² cut-offs (under 0.05 is guessing,
under 0.3 marginal) for 35 test rows and 35,000 alike, so a lucky 0.35 on a few dozen rows was
"useful". The verdict now stands on the lower end of the 95% R² interval from the bootstrap over
the test rows: the interval includes 0 means no better than guessing, a lower bound under 0.3
means marginal, and only a range that clears 0.3 throughout is useful. The headline prints the
range, so the same R² reads differently on 40 rows and on 4,000. On regression targets with no
signal, 25 of 25 runs with 40 test rows are called guessing, and a clearly learnable problem is
still useful. A result with no interval (an older one) keeps the fixed cut-offs.

The "no model at all" row used to be one cell wide: accuracy for always answering the commonest
answer, and a dash under precision, recall, F1 and AUC. On a lopsided target that guesser's F1 is
0, which flatters every model, since anything beats zero. A classification result now has two
baseline rows, each with a value under every column the models have: the common-answer guesser,
scored through scikit-learn's `DummyClassifier("prior")` and `evaluate` exactly as a model is (it is
the figure the verdict compares accuracy with, unchanged), and a guesser that answers at random in
proportion to how common each answer is, whose expected scores are computed from the training and
test shares rather than sampled, so the row is the same every time and gives precision, recall and F1
a real floor. Both are fitted on the training rows; the test rows are only what they are scored on.
The page, the sealed final table and the card show both.

A regression gets the same treatment: the training average and the training median as two
baselines, each scored on R², MAE and RMSE. On a skewed target (spend, price) a few huge values drag
the average away from where most rows sit, so the median is the stronger naive guess for the typical
miss and beating only the average flatters a model. Every model also reports `mae_vs_baseline`, its
MAE as a fraction of the median guess's MAE, which gives an absolute error the scale it lacks: 0.79
says its typical miss is 79% the size of just guessing the middle. It is in the comparison table, the
sealed table and the card's glossary, and absent where the target has no spread around its median.

There is a fourth verdict before those three: **not enough test data to judge**. Below 30 test
rows, or 10 in the rarer class, no verdict is given at all — and that includes "this model does
not work", which is just as much a claim about the test set as "this model works" is. The
distinction matters because the two failures look identical from the outside and call for
opposite responses: a bad model needs different columns, an unjudgeable one needs more rows.

And one above the floor (#119): **promising, but too few test rows to call it reliable**. Between 30 and 59
test rows a result that would have been "useful" is held back as `insufficient_evidence`. On 30 test rows the
noise bar for three candidates is about 0.73, above the 0.70 cut-off for "useful", so any lucky run that cleared
it got the strongest verdict; the #35 simulation saw that on pure noise. Sixty rows is a safeguard, not a proof:
how uncertain a score is depends on how many examples of each answer there are, their balance and the score
itself, and the headline says that reaching 60 would not make the verdict certain either.

**Inputs built from the columns, not just chosen among them.** Tuning can only move a score
as far as the columns allow, and the app was throwing columns away: a date was dropped
wholesale for having too many distinct values, and free text was misfiled as an identifier.
Four recipes now turn columns the model couldn't use into ones it can: **date parts** (year, month,
weekday, days-since), **text length** in characters and words, a **missingness flag**, and
**frequent-value pooling** that keeps a high-cardinality column by giving its common values an
input each and pooling the rest rather than discarding the column.

Each is a declared piece of data, never code, so `train_model.py` reproduces it line for line
— a recipe the export can't rebuild is a model trapped in the app, and there is a test that
runs the generated script and checks the score matches. The first three are row-wise and
stateless, so deriving them before the split cannot leak; the fourth learns which values are
common, so it lives inside the pipeline on the training fold like every other learned
statistic. And nothing applies itself: proposals arrive with the evidence behind them, off
until ticked, and re-proposed server-side rather than trusted from the request — so a recipe
on a column withheld for leaking the answer can't smuggle it back in through a missing flag.

**Two wrong reasons fixed on the way.** A date column is row-unique, so the identifier rule
claimed it and pre-ticked it for removal — which meant the recipe that would make it usable
was never even offered. Free text was claimed the same way; the RSNA run dropped a column of
radiology reports because *"nearly every row has a different value, so this identifies rows
rather than describing them"*, which for a paragraph of clinical prose is precisely backwards.
Neither is an identifier any more, and `classify_features` now names them for what they are
with what to do about them attached.

**The loop searches the columns too.** A fourth round tries the derived inputs the opposite
way round from how the run started — all of them if none were on, none if some were — with the
leading model and settings, judged on the same training folds and subject to the same
"beat the fold spread" rule. *"The derived inputs did not help"* and *"they did"* are both
findings. On a test file whose answer depends only on the weekday of a date column, the run
without them is correctly called **no better than guessing** and the run with them is
**useful**.

**Extreme values, tamed where they cannot leak.** Cleaning no longer proposes capping outliers
when a target is named — it computes the limit over every row, test rows included — so the model
plan offers the same job inside the pipeline. Ticking a column adds an `IQRClipper` step before
the imputer and scaler: it learns each column's limits (1.5 × the interquartile range) from the
training fold only, pulls values beyond them back to the limit, and loses no row. It is offered
only where some value lies past 3 × the range — a bell-shaped column puts a few values past 1.5
by chance, and a list padded with columns that have nothing to clip teaches people to tick
without reading — described by the values found, off until ticked, and it survives "Improve it"
and a page refresh. The exported script carries the app's own class source rather than a second
copy, and a test runs it and compares the score. Because the class is not scikit-learn's, a
`model.joblib` with this step needs the class to be defined before loading; the model card and
the script say so.

**You watch it work.** The search used to be a single blocking request, and the page showed a
paragraph of explanation next to a spinner for anything from twenty seconds to a few minutes.
It now streams: a line as each round *starts* (the settings search alone can outlast anyone's
patience with a still screen), each round as it finishes — rejected ones included — and the
result. The search saves its own result in the worker, so a closed tab or a dropped connection
doesn't lose it; the page says so and a refresh finds it. A comment line every fifteen seconds
keeps proxies from closing a connection that looks idle.

Doing this found a defect in every stream the app has. The client library's default closes a
request when the tab is hidden and *sends it again* when the tab comes back. Every stream here
is a POST that does something — start profiling, apply approved fixes, run a search — so
switching tabs and back re-sent it. All three now keep the one request open.

And "Improve it" after a page refresh used to fall back to the plan's defaults, because the
request that trained the model lived only in component state — which quietly turned a grouped
run into a random one. It now rebuilds the request from the saved result.

**What the churn sample actually showed** (30 September 2026). This section used to open by
saying the churn sample proved the ceiling was the columns, and that `signup_date` was the
missing signal. Running it end to end through the API said otherwise, and found three things:

- *"Improve it" crashed whenever the settings search kept a result.* The route re-added the
  `model__` pipeline prefix before handing the settings to the constructor, which rejected
  them. The tests passed because on their data the search never kept anything — the settings
  dict was empty and every check over it was vacuous. Now fixed, with tests that force a kept
  setting and fail on the old code.
- *The file already has `tenure_months`,* so `signup_date`'s parts add nothing — and with the
  derived inputs pre-ticked, the default train got slightly worse (AUC 0.825 → 0.799). The
  fourth round measured it correctly (about −0.005, inside the fold noise). Derived inputs are now
  **off until ticked**: an exclusion is pre-ticked because it guards against harm, but an extra
  input is a change, and changes are the user's to opt into. The loop tries them either way.
- *`last_name` was the model's second most important input.* With about a hundred rows per
  surname, a churn-rate spread of 0.21–0.35 across twelve of them is what chance produces, and
  the importance chart — which sums the coefficients of every category — made chance look like
  a finding. Columns holding a person's name or contact details are now suggested for exclusion
  with the reason attached (a closed list of words, so `product_name` is left alone). Leaving
  them out *raised* AUC to 0.842, and the settings gain the loop had kept shrank to within the
  noise — some of what it had "found" was fitting the surnames.

**Where the cut-off sits.** A two-class model produces a probability, and somewhere a line is
drawn; every precision and recall figure is measured at that line, and by default it sits at
0.50 because that is scikit-learn's number. The threshold sweep showed the trade for a long
time without letting anyone act on it. Now the user states what matters — *a missed case
costs 5× a false alarm*, *catch at least 80%*, *be right at least 70% of the time when
flagging*, or just *balance the two* — and which answer counts as "a case", and the app moves
the line.

The user never picks the number, and that is the design. Choosing a cut-off by eye from the
sweep, which is drawn over the test rows, is selecting on the test set in miniature — on a
small test set it is enough to manufacture a recall figure that will not survive new data. So
the line is chosen on out-of-fold predictions over the *training* rows (grouped folds when
the split is grouped, the same folds the improvement loop searches on) and the test set is
opened afterwards to report what that line actually did. Both numbers are kept: what the
folds promised and what the test set delivered, next to the default at 0.50. A floor that no
cut-off can clear is said outright rather than quietly approximated. The line reaches the run
history, the model card and `train_model.py` as a declared constant — and the card explains
that `model.joblib` doesn't know about it, because `predict()` answers at 0.50.

The delivered precision and recall carry 95% ranges from a bootstrap over the test rows at the
chosen line (class-stratified, or whole groups for a grouped split; a resample in which a rate is
undefined is dropped rather than counted as 0). The card's "over-promised" message used to appear
for any gap over ten points, which on forty positives is inside what other rows would give; it now
appears only when the promised recall is outside the delivered range, says so when the gap is
inside it, and says nothing for a result with no range. The model card's table prints the same
ranges.

**Thirteen diagnostics**, as interactive charts with a table view behind every one: ROC,
precision-recall, confusion matrix, per-class breakdown, calibration, threshold trade-off,
class balance, feature importance, permutation importance, cross-validation spread, learning
curve, correlation matrix — and for regression, predicted-vs-actual, residuals, residual
distribution, error by range.

**The learning curve is read against its own noise.** The card called a train/unseen gap over 0.15
"memorizing" and a rise over 0.05 "still climbing" whatever the folds' disagreement, so on small data
noise could produce either statement. Each point now carries the folds' spread (drawn as a band on the
chart), a statement is made only when the difference is past the old size *and* more than twice that
spread, "flattened out" is said only when the spread is small enough to rule out a real rise, and
otherwise the curve is called inconclusive -- with a note that three folds give only a rough spread. The
reading is worked out once on the server, so the page and the card say the same thing.

**One metric across the charts.** The cross-validation spread was scored in AUC for a two-class
target while the learning curve and the permutation importance beside it were scored in accuracy,
so on a lopsided target the curve could sit flat while the AUC improved and the two read as
disagreeing about one model. All three now use the primary metric (AUC for two classes, accuracy
for more, R² for a number), fixed from the training rows, and every chart and the card name it.

**Calibration, in numbers.** The calibration chart showed whether "70% likely" happens 70% of the
time but gave no figure, so two runs could not be compared on it, and the cut-off and the exported
probabilities both depend on it. Two-class results now carry the **Brier score** (mean squared
distance between each probability and what happened), the **expected calibration error** (the
count-weighted mean of |predicted - observed| over the chart's own ten bins) and the Brier score of
always predicting the training base rate, which is what the first has to be read against. They sit
in the held-out table and the card with their bootstrap ranges, in the chart's description, and in
the run history, are marked lower-is-better, and are deliberately not coloured pass or fail: the
error is noisy on a small test set. Multi-class and regression results are unchanged.

**Calibration as an action.** When the error is past five points *and* clearly past what chance
alone would show on that many test rows (on a few hundred rows even honest probabilities score
several points, so the bar is relative), the results page offers to calibrate: sigmoid, or isotonic
where there are at least a thousand training rows and a hundred of the rarer answer. It is fitted
with `CalibratedClassifierCV` on cross-validation folds of the training rows only, through the same
fold rule as everything else done to them (whole groups, copies together, forward in time), then
the held-out rows are scored once more with it and the page and card show before and after: Brier
score, calibration error, AUC, and recall and precision at the default line, which move because 0.50
now sits on honest probabilities. It is one model with one mapping (`ensemble=False`), so a sigmoid
leaves the AUC unchanged to the last digit and a test asserts it; a forward-in-time split cannot use
that form, so it averages one copy per fold and says so. A method the data cannot support is
declined with the reason and the model left alone. The cut-off is chosen on calibrated
probabilities, calibration appears in the run history, and applying it re-runs training, which
counts as another look at the test rows. A test with every held-out answer flipped shows the fitted
calibrator and the cut-off do not move.

The cut-off is chosen on calibrated probabilities. With calibration on, the out-of-fold scores the
line is chosen on come from a calibrated model, with the calibration fitted inside each fold, and
the line is applied to the calibrated model, so the precision and recall in the table are what the
delivered model does; the card says the line is on calibrated probabilities. Choosing the line
before calibrating would not have been a small error: on a lopsided target a line of 0.46 promised
81% recall and delivered 55% once the probabilities were honest, where the line chosen on the
calibrated probabilities (0.22) delivered what it promised. The cost is nested folds, outer x
(inner + 1) fits instead of one per outer fold -- 30 rather than 5 -- which measured about six
times the uncalibrated cut-off step for a random forest (roughly 2-3 s to 14-17 s at 2,000-10,000
rows) and under a second for logistic regression. No bound was agreed, so none is enforced beyond
a test that pins the fit count; the resource guard planned for Milestone 3 is where a ceiling
belongs. The cheaper alternative, fitting the mapping once on the pooled out-of-fold scores and
applying it to them, costs no extra fits but lets the mapping see the rows it is scoring, which
flatters an isotonic fit.

The exported `train_model.py` rebuilds the calibrated model: the same method, the same
`ensemble` setting, and the same folds listed explicitly (stratified, whole groups, copies together,
or forward in time), so it reproduces the reported accuracy and Brier score to four places; the
script now prints the Brier score of every two-class model, and the prediction snippet says the
probabilities are calibrated and what that does to the default line. Tests run the generated file
in a subprocess for a plain, a grouped, a dated, a copy-keeping and a sealed run, for both methods.

**Checking the choice against other seeds.** Random forests and boosting are fitted with seed 42
everywhere, and a result that holds only for that seed is not a result. When one of them is chosen, it
is cross-validated again on the same training folds with four more seeds and the spread of its fold
score is set against its lead over the runner-up: when the spread is at least the lead, the page and the
card say which of the two comes out ahead depends on the seed, not on the data; otherwise a quiet line
says it was checked. Logistic and ridge regression are marked as having no randomness (they take a seed
but their fits are deterministic) and report "not applicable"; above 20,000 training rows the check is
skipped and says why. It reads the training folds only, and a case in the integrity suite flips every
held-out answer to show it does not move. The price is four more cross-validations of the chosen model.

**What the chosen model adds over its best single input.** A model that scores well may be doing little
more than one strong column. The simplest model for the task (logistic or ridge regression) is
cross-validated on each input column alone, on the training rows and the same folds the candidates were
compared on, and the best is stored as `baseline.best_single_column` with its column, fold score and a
paired fold-by-fold difference against the chosen model. The comparison table shows it as a row and the
page and card say whether the chosen model's lead is more than noise or whether most of what it does may
come from that one column. It is skipped, with the reason shown, for a single input column, more than 40
input columns or more than 50,000 training rows. The simplest model is linear, so a column whose effect is
a U-shape under-scores here; the sentence says "on its own", not "is all the model uses". A case in the
integrity suite flips every held-out answer to show it does not move. The price is one cross-validation per
input column of a fast model.

**Why this model?** The model page and the model card now answer, in order: how the model was chosen (the
metric, the folds, repeats, and the one-standard-error rule when it applied), why each alternative was not
(its fold score against the chosen model's, whether it was within one standard error, and for the closest
rival whether the folds can tell the two apart), what constrained the choice (the split and whether the folds
respected it, copies kept together, a sealed holdout, withheld columns, a cut-off, calibration, and whether
the app's recommended split was overridden) and what the improvement search tried and rejected. It is
`why_this_model.explain(result)`, a pure function of the stored result, attached whenever a result is served
and called again by the card, so the two cannot differ. No sentence comes from a language model, and each
carries the result fields it rests on with their values. A choice that is not clearly better than its rival
(or a model picked by default order, or on the test set in an old result) is a warning and leads the panel.
Results saved before it existed get one computed on read.

**How these numbers were obtained (model card).** Every card now has a section before the results saying how
the rows were divided (and whether that is the split the app recommended), how the model was chosen, how often
the held-out rows had been used when it was scored, and, where they apply, the sealed final holdout and whether
it was opened, checks on new data, calibration, the cut-off, and overlaps such as test rows that are copies of
training rows or fixes worked out over every row. It ends with what the numbers support (with the plausible
range of the main score) and what they do not (a later period under a random or grouped split, data collected
differently, an independent estimate once the holdout has been reused). It is assembled in code from the result
and its evaluation record, so no figure in it passes through the language model, and the card route now reads
the result with its later evidence so the new-data and final-holdout lines are present. A card is written once
and kept, so those lines are as of the day it was first requested.

**Before you rely on this, under the verdict.** The cautions the model card computes (a reused or exhausted
holdout, fixes worked out over every row, test rows that are copies of training rows, a small test set, thin
classes, a random split, withheld or derived columns, an unreachable cut-off, a searched model) are now
`model_card.caution_items`, each with an id and a severity, ranked most severe first. The model page shows the
top three in a box right under the verdict headline with a count of the rest and "Show all", in the card's own
words, and the card prints the same list in the same order. The order is a judgement, written down beside
`SEVERITY_ORDER`: *high* means the headline number is wrong in a known direction (copies in the test set, an
exhausted holdout), *medium* that the scores are thin or the model is not what was asked for, *low* is context
every reader should have. No caution in the box comes from the language model. The two notes the verdict card
used to print itself (copies, whole-file statistics) are now shown only for a result served without the list.

**One way of saying "cannot judge".** The verdict on a small test set, the drift check on a small file, the
check against a new file's real answers, and a cut-off that could not be chosen each used to decline in their
own words and styling, and the cut-off simply vanished. They now share a block (`not_judged.not_judged`:
`{status: "not_judged", what, have, need, unit, sentence}`) and one sentence pattern, "Not enough {what} to
judge: {have} rows, at least {need} needed." (or "Cannot judge: {reason}." when the obstacle is not a count),
shown by one component in the same sky treatment, which is deliberately not a failure colour. The cut-off
card now appears when a cut-off was asked for and could not be chosen, giving the reason (no probabilities,
too few of the rarer answer or too few groups to make two folds, too few rows to fold by date), as
`operating_point_not_judged` on the result; `operating_point` itself stays empty so nothing that reads the
threshold changes. The existing headline still follows the sentence as the explanation.

**A refused or failed training offers a next step.** The model page used to show the server's message in a box
and nothing else. The errors a page can act on now carry a stable `code` (in the `{error, detail}` body, in the
streamed error event, and on `ModelingError`): `data_blocked` links to the failing readiness checks,
`too_few_labelled_rows` explains and links to the readiness checks, `no_usable_columns` lists why each column was
left out and opens the column chooser, `target_missing` / `target_unusable` send the user back to choose a
column to predict, `split_unusable` (a date or grouping column that cannot be used as asked) opens the split
chooser, and `no_model_trained` opens the column and model chooser. A code the page does not know, or none, shows
the same message box as before, and an error without a code has exactly the body it always had. The codes are
listed in the `TrainingFailedError` docstring and must not change meaning.

**The audit report mentions the model.** A session that trained a model now gets a short "Model built from this
data" section in the audit report, before the changes: the model chosen, rows trained on and held back, its main
score with the plausible range, the verdict, and the same lines the model card prints under "How these numbers
were obtained" (how the rows were divided, how the model was chosen, how often the held-out rows were used, the
sealed holdout, checks on new data), with a pointer to `model_card.md` in the export bundle. It is read from the
stored result and the evaluation record, so no figure passes through the language model, and it is absent when no
model was trained. Anything that changes the model's evaluation (training again, opening the sealed holdout, a
counted check on new data) marks a written report stale, so the next export rebuilds it; a report that was never
written is left alone.

**Readiness checks say where to go.** The checks that find something now carry `actions`, places to navigate
to and never something applied: a column that gives away the answer offers "Leave '<column>' out of the model"
(up to three), a column that repeats across rows offers "Split by '<column>'", and a missing or unnamed target
offers "Choose a column to predict". The panel shows them as buttons on the failing check only. The first two
open the model page with the choice already set up in the form (a column left out, a grouped split on that
column) through `exclude`, `split` and `group` in the address; the user still reviews the form and presses
train, and a column the plan does not offer is ignored.

**Repeated folds when a small file is compared.** With a few hundred training rows one 5-fold
partition can rank two close candidates one way and another partition the other way round. Below
2,000 training rows, choosing the model, tuning it and the fold spread shown beside the score now
repeat the folds three times with different shuffles (15 fits a candidate instead of 5). Measured on
two logistic regressions that each see one of two equally informative columns -- so only the partition
decides the winner -- the share of partitions agreeing on the winner rose from 0.905 to 0.96 over ten
files, and on the close calls from about 0.76 to 0.90; with candidates further apart every partition
agreed either way. The one-standard-error rule still takes its error over the folds of one partition,
and the paired comparison uses the correction for repeated folds, so repeats are not counted as more
independent evidence than they are. Grouped and date splits, the cut-off and calibration are unchanged:
the last two need every row validated exactly once. The price is three times the fits on small files.

**The simplest model the folds cannot separate from the best.** The winner used to be the raw
highest cross-validated score, so a forest that beat logistic regression by 0.002, with the folds
disagreeing by 0.03, "won" although the evidence does not tell them apart. It is now the
one-standard-error rule: among candidates whose mean is within one standard error (the fold spread
over the square root of the number of folds) of the best, the simplest is kept, "simplest" being
a written `complexity_rank` on each model rather than the order of a list. When the rule changed
the answer the page and the card say which model scored highest and why the simpler one was kept;
when it did not, they say nothing. The improvement loop's starting family uses the same rule, so
a train and a search cannot begin from different models on the same evidence. It reads fold scores
only, and a test flips every held-out answer to show the choice does not move.
Since 28 December 2026 a weighted ensemble that scores best is kept rather than handed back to a simpler member:
its score is already held out, and handing it back cost accuracy on the development tasks (docs/benchmarks, "A top
ensemble is kept"). Between single models the rule is unchanged.

**Saying when two models cannot be told apart.** One winner in a table reads as a ranking whether
or not the evidence separates the models. Every candidate is cross-validated on the same folds, so
`score_config` now returns each fold's score and the chosen model is compared with its closest
rival -- the raw highest scorer when the rule kept a simpler model, otherwise the second-highest --
fold by fold. The interval on the average gap uses the Nadeau-Bengio correction, because folds
share training rows and the plain paired interval calls differences real far too often. When it
includes zero the page (under the comparison table) and the card say the two are within the noise
of each other, with the gap and its 95% range, and why one was kept; when it excludes zero they say
nothing. If the rule kept a simpler model against a lead the folds do show consistently, the note
says that lead is not noise instead of calling it indistinguishable. With three folds (large files)
the interval is very wide, which is the honest answer.

**How far a score could move.** "AUC 0.78" on 60 rows and on 6,000 used to look identical. The
chosen model's headline held-out metrics now carry a 95% interval from a percentile bootstrap over
the test rows — `0.78 (0.71–0.84)` — resampled within each class so a rare class cannot vanish
from a resample, and by whole groups for a grouped split, where drawing a customer's rows one at a
time would claim certainty the data does not hold. It is one `predict` and arithmetic over
resample weights, so it costs about 0.04 s on 500 rows and 0.3 s on 20,000; below the size at which
a verdict can be given at all it prints nothing. The primary metric's interval goes into the run
history, and the sealed final evaluation carries its own. A test shows that the bootstrap's point
estimates equal `evaluate`'s to the last digit, and that on a problem with a known AUC a 95%
interval contains it close to 95% of the time.

**A change between two runs is only coloured when it is real.** The run history painted any
difference above 0.0005 green or red, so +0.01 on a few hundred test rows -- well inside what
those rows could produce by chance -- read as "this helped". Each run now keeps the predictions
it made on the test rows (`run_predictions/<run>.npz`, removed when the run falls off the
history), and two runs trained on the same data under the same split are compared row for row: a
paired bootstrap scores both on the same resampled rows, which cancels what they share and is far
more sensitive than comparing two separate intervals. A difference whose 95% range excludes zero
is coloured and shows that range; one that straddles zero says "within the noise". Runs that
cannot be paired (an older run, a different split) fall back to comparing their stored intervals,
and a run with neither gets no verdict and no colour rather than the old fixed threshold.

**Every number says what kind it is.** The app shows three kinds of score that are not
interchangeable — fold scores on the training rows (*exploratory*), the one-time score on rows
nothing was chosen against (*held-out evaluation*), and a score on newly uploaded rows (*new
data*) — and used to print them alike. Each now carries a label, and the held-out one carries
how many times those rows have been used. The table comparing models leads with the fold
scores and spreads that actually chose between them, where it used to print every candidate's
test score and mark one "chosen", which read as though the highest test score had won; the
others' held-out scores are behind a button that says why choosing by them would bring back
the problem. The model card makes the same split.

**An improvement loop** (newest). Searches model settings and the other model types, optionally
until a target you name. Built so it cannot fool itself: the test set is split off once and
never touched during the search, every round competes on cross-validated folds of the training
data, and a round is only accepted if it beats the incumbent by more than the folds disagree
with each other. It stops on its own and says which of three reasons — target reached, target
out of reach, or the rounds stopped paying for themselves — and it shows the rounds it
*rejected*, because "tuning this data didn't help" means the ceiling is your columns.

**A time limit on the search (#47).** "Try to do better" takes an optional "spend at most N minutes". The
deadline (a monotonic clock, counted from when the search starts) is checked before each round, before each
runner-up family in the third round, and between the settings inside a search, so the search returns within the
limit plus the time one setting takes to score. The settings search is now an explicit loop over the same draws
`RandomizedSearchCV` used (a test holds it to the same winner, score, spread and fit count), so a search cut short
reports the best of the settings it reached, a prefix of the sequence a full search would have drawn. Rounds that
did not run are listed in the trail marked "Not run: time limit", and the run's stop reason is `time_limit`. A goal
that was met still wins over the clock. The final refit and the single scoring on the held-out rows come after the
limit, so the response takes a little longer than the limit; the limit bounds the search, not the report. The
integrity suite checks that a limit which bites stops at the same place whatever the held-out answers are.

**A seam for search strategies (#48).** The settings search sits behind a small interface (`tuning.SearchStrategy`:
`run(build, space, X, y, *, splitter, metric, budget, deadline, groups)`), with random search, the loop that was
already there, as `RandomSearch`; `tuning.search` settles what every strategy needs the same way and hands the rest
over. Nothing changed for the user: a test holds it to the previous output. The strategy's name travels with the
result (`SearchResult.strategy`), into each settings round of the trail, the trail's footer and the run history, so a
second strategy can be told apart from the first. It was kept to what random search and successive halving both
need, with no hooks for strategies that do not exist.

**Successive halving (#49).** A second way to search settings, `search_strategy: "halving"` on the improve request
(random stays the default; choosing automatically is #50). It scores many settings on a few folds, the best third on
more, and the best third of those on all of them, and spends about a third of random search's fits for the same
budget while looking at twice as many settings. The resource is cross-validation *folds*, not training rows (the
issue suggested rows): the folds are cut once by the same splitter random search uses, so grouped and forward-in-time
folds hold at every rung without cutting the data a second time, and the survivor ends with a score on every fold,
which is the only score the improvement loop compares with the incumbent. The trail lists each rung (settings, folds,
best score, how many went on). The trade-off, stated on the class: early rungs rank on a few noisy folds, so a setting
that only shows its worth across all of them can be dropped before it gets there. With fewer than six settings or three
folds there is nothing to halve over, and it searches at random and says so. It checks the deadline between settings;
if the time limit hits, the leader is finished on the remaining folds so what is reported is still a full score.

**The search strategy is chosen for you (#50).** "Try to do better" no longer needs the user to know which search
suits their file. `tuning.choose_strategy(model, training_rows, budget)` is a pure rule: halving when the model has at
least 12 possible settings, the budget is at least 12 and there are at least 5,000 training rows (below those, fits
are cheap and scoring fewer folds saves little and only adds noise); random search otherwise. It is decided for each
settings search, so a small linear model and a large forest in the same run can use different ones, and the trail says
which was used and why in a sentence for each search. `search_strategy` on the improve request overrides it
("random" or "halving"); an override is respected, recorded as the user's, and a halving search that finds nothing
to halve says it fell back. The run history shows the strategies used. The three thresholds are a first guess to be
revisited with benchmark data on real files; moving them changes which strategy a run uses, never what either does.

**A search winner is checked on fresh folds (#51).** The settings search returns the best of several noisy fold
scores, so that score is biased upward and a setting that is no better can clear the gain rule by being the luckiest.
A winner that clears the rule is now re-scored, together with the incumbent it would replace, on folds the search did
not select on (a reshuffle with another seed; under a date split or ungrouped-regression groups, which cannot be
reshuffled, one more fold, a weaker guarantee that the code says so), and has to clear the gain rule there too. Both are
re-scored so the comparison is like for like, which costs two cross-validations a round whatever the budget. The trail
shows the score on the folds it was picked on beside the fresh-fold score and what it would replace; a winner that did
not hold says so and the incumbent stays; the check is skipped, and the winner refused, if the time limit has passed.
The fresh-fold check alone was not enough. Measured on pure noise (`backend/scripts/measure_winners_curse.py`), the
settings round accepting a setting: logistic regression 0 of 25 seeds before and after; gradient boosting on 80 rows 9 of 25
before and still 8 of 25 with the check. Those were not luck: every one scored exactly 0.500 AUC on fresh folds (a model that
predicts the same for everyone) against a default that overfits the noise to 0.29 to 0.49. So a winner must also be *clear
of chance*: above what guessing scores (0.5 AUC, the commonest answer's share of accuracy, 0 R-squared) by more than its fold
spread. A change that only brings a model up to chance is not an improvement: with no signal every setting is chance. With
both, gradient boosting accepts a setting in **0 of 25** seeds (the issue asked for at most 1), and logistic regression stays
at 0. The same floor applies to the combinations and ensemble rounds; the trail says "it only brought the model up to
chance" when it is the reason.

**A processing limit on one request (#62).** Deep diagnostics were already skipped above 20,000 rows, but plain
training, model choice and the improvement loop had no limit on rows times candidates times folds, so a large upload
could keep the single API process busy for as long as it took. `modeling.estimate_cost` puts a number on a request in
"row-fits", with each family weighted by how dear a row is to fit (linear 1, boosting 25, forest 40), and
`Settings.training_cost_limit` (`TRAINING_COST_LIMIT`, default 30 million, 0 for none) is the most a request may be
estimated to cost; a file of about a hundred thousand rows passes unreduced. Over it, in order: model choice is made on
a sample of the training rows (whole groups for a grouped split, answers in proportion for a classification; never
for a date split, whose folds are cut by timestamps), then the dearest family is skipped, repeatedly, then the request
is refused with `too_large` and how many rows would fit. The final fit is still on every training row, the test set
takes no part, and whatever was reduced is stated in the result's `resource_limits`, in the model card and in the
cautions box. The improvement loop never samples, so it skips families and trims the search budget instead. Within the
limit nothing changes. A real 200,000-row run lives in `tests/slow` (`pytest -m slow`), left out of the default run: with all three
families it was estimated at 42 million, compared on 98,181 of the 160,000 training rows to come to 30 million, and took
46 seconds on a multi-core laptop. The weights err towards caution (a forest fits in parallel), and the limit is one
setting if a deployment wants it looser.

**A round that asks whether each input earns its place (#57).** Every usable column is an input, and a weak or noisy one
adds variance, most of all on a small file. After the other rounds, the loop ranks the inputs by *fold importance*: for each
validation fold the incumbent, fitted on that fold's training rows, is scored with one input's values shuffled, and the
drop averaged over the folds is that input's importance. It never touches the held-out test rows, nor any row the model was
fitted on, which is what makes an importance of zero or below mean something. The inputs that did not matter (at most half
of them) are removed, the model is re-scored, and the smaller set is kept only if it clears the same gain rule as every
other round; if not, the lowest-ranked third of them is tried, because correlated inputs share their importance. The trail
lists each removed input with its importance and spread; the removed inputs are withheld from the rebuilt model and so from
the exported script, shown on the model card under "Columns not used" with their own reason (not as the user's exclusions),
and kept apart from the user's exclusions in the result. With fewer than four inputs there is nothing to rank. The round is
skipped, and says so, when the time limit has passed.

**Target encoding for columns with too many values (#58).** A postcode or product code has too many values to one-hot
encode and was either dropped or reduced to its commonest values. A column that repeats (about two rows a value or more)
and is not already offered as "keep the common values" can now be replaced by the average answer for each value, offered
in the derived-inputs list with its reason and ticked like any other proposal. It is scikit-learn's `TargetEncoder` inside
the pipeline, which encodes each training row from the other internal folds so a row's own answer is never in its own input,
all within the training fold; validation and test rows are encoded with the full training fit, and a value never seen in
training is encoded as the overall average. A column of random ids gains nothing from it (a test), where an encoding worked
out over every row scores far above chance (so the test can tell). Its internal folds do not know about groups, so it is
declined for a grouped split and for identical rows kept together, and the result and the cautions say so. The improvement
loop's derived-inputs round tries it along with the other recipes under the gain rule, and the exported script builds the
same encoder with the same folds (a test runs the script and compares its accuracy).

**Combinations of inputs (#59).** A linear model cannot form a ratio or a product, and some relationships only show as
one (spend per visit, tickets per month of tenure). After the other rounds the loop takes the numeric inputs that matter
most on validation folds (the same fold importance the previous round uses), tries the products of up to four of them and
two ratios, at most eight pairs, and keeps a combination only if it clears the gain rule against the incumbent *and* holds on
fresh folds, since the best of several tried is the luckiest of them. At most two are kept, the second scored on top of
the first. A combination is a row-wise recipe (`interaction`), so it is computed before the split and cannot leak; a zero
denominator is blank, never infinite; it is never proposed up front, but its id names the pair (`interaction:product:a x b`),
so it is rebuilt for the final model, the next plan shows it ticked with its evidence, and the exported script computes it
with the same lines `apply` runs (a test compares the two, with zero denominators). The trail lists what was kept with the
check on fresh folds, and how many pairs were tried. On data with no signal nothing is kept.

**The strongest models, averaged (#54, #55).** Two models that make different mistakes can average to fewer than either.
The loop's seventh round averages the incumbent with the strongest runner-up, each with the settings its search found (a
soft-voting classifier, which averages probabilities, or an averaging regressor), scores it on the run's own folds
(grouped or forward in time when the run is), and keeps it only if it beats the incumbent by more than the folds disagree,
holds on fresh folds, and is clear of chance. An ensemble is a registry spec whose members are data
(`[{"model", "params"}]`), so the app and the exported script build it from the same values: the script imports every
member and writes the `VotingClassifier(estimators=[...])` out in full, and a test runs it and compares its accuracy.
Ensembles are never ordinary candidates in the plan; they are made by the loop from models it has scored. An ensemble has
no single importance ranking, so none is shown rather than a misleading one; the card names what it averages.

**Training with the costs you stated (#60).** A cost objective ("a missed case costs 8 times a false alarm") used to move
only the cut-off, after a model fitted to a different trade-off had been chosen. When the user states costs for a
two-answer target, the loop's eighth round trains the incumbent again with every row weighted by the cost of getting it
wrong (`CostWeighted` in `cost_weighting.py`, a wrapper inside the pipeline, so every fit uses it: the folds, calibration,
the cut-off's out-of-fold scores and the final model). It compares the expected cost per row at the best cut-off, fold by
fold on the same folds, and keeps the weighting only when the paired difference is clear of the folds' disagreement. Kept
weights are rebuilt for the final model, copied into the exported script with the class's own source, and stated on the
cut-off card and the model card; either way the trail shows both costs. Measured on 15 seeds each with random forest and
gradient boosting: never kept on noise, and on a plain signal never kept either. Once the cut-off is chosen with the
costs, re-weighting mostly makes the same shift a second time, so the usual finding is "the cut-off is enough", and the
round says so rather than adding a wrapper that does not pay.

**Both forests take part on number-coded targets (#126).** On a target coded 0/1 or 1/2/3 the random forest and
extra trees failed every cross-validated comparison, so the plain train chose between logistic regression and gradient
boosting only and the improvement loop could never tune them; the log said only "Configuration failed to score". The
app hands its classifiers text labels when it cross-validates, and scikit-learn 1.9 (1.9.0 and 1.9.1) cannot apply
`class_weight="balanced"` in a forest to text that reads as a whole number: `compute_class_weight` looks up `int("0")`
in a dict keyed by `"0"`. Yes/no and 1.0/2.0 labels were never hit, which is why the samples and tests missed it; the
accuracy benchmark (#124) found it on OpenML's `Australian` and `cmc`. `forests.py` subclasses both forests to compute
the same balanced weights on the path that works and fit with them as row weights -- the same probabilities as
scikit-learn's own class, checked with and without row weights -- and `ModelSpec.build` makes those. The exported script
still names scikit-learn's classes (it trains on the file's own labels), and `predict.py` ships the module. A test fails
the day scikit-learn fixes the bug, so the workaround can go.

**A record of what you tried.** Results used to overwrite a single file, so retraining
discarded the previous run — which made the question people actually ask unanswerable: *did the
thing I just changed help?* Every run is now kept with its settings, its headline number and
its verdict, and the table shows the change between consecutive runs, because the subtraction
is the finding.

Runs survive a cleaning change rather than being wiped by it. Comparing across one is often the
most interesting comparison available — it just has to be labelled, so each run carries a
fingerprint of the data it trained on and anything older is marked *trained before the data
changed* and excluded from the arithmetic.

A run from before a cleaning change can show what changed since (#71). Each dataset version now keeps the applied fixes
behind it, so `GET /api/session/{id}/versions/diff?from=&to=` rebuilds both versions from the upload by replaying those
fixes and compares them. Replay keeps each row's position in the upload as its label through every row it drops, so the
two versions line up row by row even after rows were removed: the diff gives rows removed and added, columns added and
removed, changed cells per column on the rows both have, and the fixes applied and undone in between. A rebuild is
checked against the version's fingerprint, and the diff says when it does not match. Above five million cells the
per-column counts are skipped and the summary stays exact. A version recorded before versions kept their fixes gives
counts only. In the history table, a run trained before the data changed offers *What changed since*.

A change that cannot be compared says why (#97): *not comparable: data changed*, *different metric (roc_auc →
accuracy)*, both, or *no score to compare*. When the data changed and both runs recorded their data version, the cell
links to what changed between the two.

Any two runs can be compared, not only neighbours (#68). `GET /api/model/{id}/runs/compare?a=&b=` lists every setting
that differs (columns, derived inputs, clipping, split, models, chosen model, tuned settings, calibration, cut-off),
says whether the two can be compared at all (the same data, metric and target) and whether on the same held-out rows
(the same split too), gives each shared metric's difference, and gives the primary metric's difference with its
uncertainty: paired on the shared rows when it can be, from the two stored intervals otherwise, and nothing for runs
that cannot be compared. One sentence says what it means: *Leaving out 'region' did not change roc_auc beyond the
noise.*

The history table puts that comparison on the page (#69). Each run has a *compare* checkbox (labelled for screen
readers and reachable by keyboard); picking two opens a panel with the sentence first, then what differed (older and
newer side by side), the paired range when there is one, and the shared scores, with a note that only the headline
metric is judged against the noise. Runs that cannot be compared say why and show no difference in score.

The record is checked, not only kept (#72). `POST /api/model/{id}/runs/{run_id}/reproduce` re-runs a run's recorded
request on the same data (refused when the data or the target has changed, or the run predates recorded requests) and
compares every metric of the chosen model within 1e-6. Every model here is seeded, so a plain train and a search both
reproduce exactly on the same software. A mismatch lists the likely causes: a library version that differs from the
recorded one, changed defaults or seeds in the app, a time-limited search, a different model chosen. The re-run is
not saved and is not a look at the held-out rows: the configuration was fixed before the score, so nothing can be
chosen by it. It is recorded in the ledger as its own `reproduction` event, and ADR 0001's table now lists it (and the
restore route). The outcome is kept on the run's history entry and shown in its row, with *Check it reproduces* on
any run that recorded its request.

Each run's model is kept too (#66). A run writes its result and fitted pipeline to its own folder, `runs/<run_id>/`,
and `current.json` names the one in use; every route reads through that pointer, so nothing about the API changed. A
cleaning change no longer deletes models: it unsets the pointer and marks each stored run as trained on data that has
since changed. The oldest runs beyond `MAX_STORED_RUNS` (default 10; a fitted forest can be tens of megabytes) are
pruned, never the one in use, and the session's retention sweep still removes everything. The export bundle carries
the current run's pipeline. A session from before run folders still reads its single files until it next trains.

An earlier run can be brought back (#67). `POST /api/model/{id}/runs/{run_id}/restore` makes a stored run the model in
use if it was trained on the data as it is now, judged by the content of the data, so an undo back to that data makes
it usable again. Otherwise it is refused with a 409 (`data_changed`) and the reason. The result, download, script, card
and export bundle all follow the pointer. Nothing is refitted and the held-out rows are not looked at again, so the
ledger records no new look. The history records the restore as an event with no score, which comparisons skip; the
history response names the run in use and the runs still stored, and the table offers *Make this the current model* on
each stored run trained on the current data.

Each run also records what exactly produced it (#63): the Python, scikit-learn, pandas, numpy and joblib versions;
every seed (split, model, search, the fresh folds a winner is confirmed on); the request as the server validated it;
how long it took; the dataset version it trained on; how the model was chosen, with each candidate's fold score; and
a `config_hash` over the request, the data's content fingerprint, the defaults in code (test size, folds, repeats,
budget), the seeds and the processing limit. Two runs with the same hash on the same software should give the same
numbers; the software versions are kept beside the hash rather than in it, so "same configuration, different
scikit-learn" can be named. The streamed and the blocking search hash alike, and an undo back to an earlier state
hashes like that state. The metadata rides on the saved result too, and the history table shows it under each run's
*how it was made*; runs from before it was kept say *not recorded*. Gathering it can never fail a run.

Each run also keeps the fixes it was trained after (#75): a snapshot of the applied entries of the action log, with
their ids in the history entry. The log changes after the fact (an undo, a chat instruction), so the export bundle now
writes `clean.py` from the current run's snapshot rather than from whatever the log says at export time, and
`GET /api/model/{id}/runs/{run_id}/clean-script` returns any stored run's own script. Without a current run the bundle
uses the log as it stands. The model card names the data version and how many approved fixes produced it.

Attempts that produced no model are in the record too (#64). A train or search the readiness checks refused, or one that
failed during fitting (a split that could not be made, no usable columns, an unexpected error), leaves an entry with
`status` `refused` or `failed`, the reason the user was shown, its code, the request and the data version, in the same
shape as a run's entry. The table shows it in sequence with the reason, and score changes compare each run with the last
run before it that had a score; the *current* label stays on the model in use. Recording an attempt never replaces the
error the user needs to see. In a successful run, a candidate that did not train gives its reason in the held-out table
instead of a row of dashes.

A search the process never finished is recorded too (#65). Each search writes a marker under `searches/` as it starts,
adds each round as it finishes and removes the marker on the way out, whether it was saved or failed. While it runs, a
background thread touches the marker every 30 seconds, so a long round never looks dead. A marker silent for two
minutes can only belong to a search whose process died (a restart, a deploy, a crash), and the next read of the history
turns it into an `interrupted` entry listing the rounds that had finished. Markers are per search, so two searches in
one session never share one.

The history is no longer cut to 20 entries without a word (#70). It keeps up to 500 (an entry is a few hundred bytes),
and `GET /history` returns a page at a time (`?limit=&before=`) with `older_count` and `next_before`. The comparisons
are worked out on the whole history, so a run on the edge of a page is still compared with the run before it, and
only for the runs on the page, since each one reads stored predictions. The table says how many older entries exist
and loads them on request.

**Artifacts you can leave with.** `train_model.py` that rebuilds the model from scratch
(tuned settings included), the fitted `model.joblib`, and a written model card that says what
not to trust. A test runs the generated script in a subprocess and checks it reproduces the
reported metrics.

Both scripts say which software produced the numbers (#73). `train_model.py` lists the Python, scikit-learn, pandas,
numpy and joblib versions the run recorded (this process's, for a result saved before runs recorded them), and
`clean.py` lists Python, pandas and numpy. The install line pins each library to the same minor series
(`scikit-learn~=1.7.0`): exact pins fail on a Python the old wheel was never built for, and open requirements install
whatever is newest. At start-up each script compares the installed versions with the ones used and prints a note when
they differ; it never refuses to run. The model card has an Environment section with the versions, seeds,
configuration hash, data version and training time, or says *not recorded* for an older run.

A saved model is checked before it is loaded (#74). `model.joblib` is a pickle: a file changed on disk could run
anything when unpickled, and one loaded under another scikit-learn could load and predict differently. Each saved model
has a `model.json` beside it with its SHA-256 and the Python, scikit-learn and joblib versions that wrote it. Every load
in the app goes through `model_store.load_pipeline` (a test greps for any other), which refuses a file whose checksum
does not match and a model saved by a different scikit-learn minor version, with a 409 saying why and to retrain; a
different bug-fix release only adds a note. The export bundle carries `model.json`, and the card's loading snippet says
to check it (and, for a model trained with stated costs, to copy its `CostWeighted` class first).

Each model also has a written contract for its input (#76): `schema.json`, saved in its run folder, carried in the
export bundle and summarised in the model card. It lists every source column the model needs -- the file's own
columns before derived inputs are made, including those only a derived input reads (a date column behind its date
parts, both halves of an interaction) -- with its kind, type at training, blank share, range and quantiles or the
categories seen with counts (capped at 50), and the derived inputs that read it; plus the target and its labels. It
is built from the training rows only, and the integrity suite puts values far outside training into the held-out
rows to show they never reach it.

A new file is checked against that schema before it is scored (#77). The apply response carries a `validation` block:
missing columns (*blocking*: the run stops and names them), unexpected columns (ignored and listed), and per column
the type problems (values that are not numbers or not dates, treated as blank), values never seen in training,
numbers outside the training range, and blanks where training had none -- each a *warning*, with a count, up to five
row numbers and example values. Every row of the predictions file gets a `dataclean_validation` column saying what
its problem is, and the Apply page shows the findings. Vectorised per column: 100,000 rows of 20 columns check in
about 0.2 seconds.

Earlier applications stay reachable (#89). Each application writes a small `summary.json` beside its files (the file
name, when, rows in and kept, the input-drift verdict, how many rows the schema check flagged, whether there are
predictions, the model it used), `GET /api/apply/{id}` lists them newest first, and the Apply page shows them with
their downloads.

What the model predicts is tracked across those files (#87). Each application's summary keeps the distribution of
its predictions -- the share flagged and probability quantiles for two classes, the class shares for more, the mean
and quantiles of a value -- and `GET /api/model/{id}/prediction-history` sets them against the same summary of the
model's own held-out predictions at training time, at the cut-off it answers at, so the two are comparable. The model
page shows the table: a jump in the share flagged is often the first sign something changed, before any answers
arrive.

The apply report answers three separate questions (#85), because each answer means something different: inputs that
moved do not mean worse predictions, and stable inputs do not mean the model still works. **Inputs** is the drift
check; **predictions** compares this file's predictions with the training-time reference by a stated rule (for two
classes, the 95% interval of the difference in the share flagged excludes zero; for several, the class mix moved by at
least 10% of rows; for values, the median moved by more than half the reference's interquartile range); and
**performance** is stated only when the file has answers -- otherwise *unknown, no answers yet*. A one-line summary
says what the combination means, and the Apply page shows the three side by side.

Late answers are reported for the period they cover (#86). Outcomes often arrive weeks after the prediction, so a
file's recent rows may have no answer yet, or answers only for the cases that resolved quickly. When the rows are
dated (the model's own time column, or the first column that reads as dates), the performance check reports the date
range of the rows with answers against those without, and warns when the answered rows are under half the file or
bunched in its older part. An optional outcome window on the Apply page ("answers take up to N days") leaves out the
rows too recent for their answer to have matured, and says how many.

The export bundle has a `predict.py` that does what the app's *use this on a new file* does (#88): the approved
cleaning with every learned value written in, the check against `schema.json` with the same blocking rule and message,
the derived inputs, `model.joblib` checked against `model.json`, the stored cut-off, and every input row written back
with its prediction or the reason it has none. It runs with the app's own code: the modules that clean, check, prepare
and score are copied unchanged into an `app/services/` folder beside it, which also lets the pickled model find the
app's clipping and cost-weighting steps. The predictions file is assembled by one function both use. An acceptance
test applies a file in the app, runs the bundle's `predict.py` on it in an isolated Python, and requires the two
outputs to be identical byte for byte; it needs only pandas, numpy, scikit-learn and joblib, which a test checks.

The export is also checked against the user's own model, not only fixtures (#78). *Check the export rebuilds the model*
on the export page (`POST /api/export/{id}/verify`) runs the exported `clean.py` and `train_model.py` on the session's
upload in an isolated Python, with a time limit, and compares what the rebuilt model says about each held-out row with
what the app's model said: the same answers and probabilities within 1e-9. (`train_model.py` has a dormant
`--held-out-predictions FILE` option for this.) The outcome -- passed, or failed with the first differing rows, or an
error such as the time limit -- is saved as `acceptance.json` beside the model and carried in the bundle. It is run on
request, because it retrains the model, and never blocks or fails a download.

The same check scores the inputs that break real deployments (#79). From the schema it builds probe rows -- a typical
row, then for each input column the same row with that column blank, a category never seen in training, a number
written as text, a value that is not a number, a date that is not a date -- and scores them through the app's own path
and through the exported `predict.py`. The outputs must agree row for row (or both refuse with the same message);
any probe row where they differ fails the check and is named in `acceptance.json` and on the export page.

**Replacing the model in use (#80).** The honest way to replace a model is to compare it (the champion) with a
candidate (the challenger) on the same recent labelled rows, against criteria stated before the results are seen.
A *comparison* names the two runs and carries its criteria (#81): a deciding metric with a minimum practical
improvement, and mandatory constraints from a closed, typed set -- a metric at least or at most a value, no worse than
the champion by more than a tolerance, no new required input columns. Criteria are data, never code (a constraint
that is not one of those kinds is refused with a 422), and they can be changed only until the comparison is
evaluated; after that an edit is refused with a 409, because criteria changed after seeing the results would be chosen
to fit them.

The comparison is evaluated on a labelled file both models have never seen (#82). Each run applies its *own* cleaning,
with its own learned values (from its snapshot of the log, #75), its own schema check and inputs, and answers at its
own cut-off. Only rows both can score, with an answer, and not in the file the models were built from are compared,
and the rest are counted by reason. Each model's metrics come from the same code as the bootstrap; the deciding
metric's difference is paired on the shared rows and passes only if the improvement is at least the stated minimum
*and* its 95% range is above zero. Every constraint reports pass or fail with its evidence. Evaluating freezes the
comparison (a second evaluation is refused: start a new comparison for another file), and each model's score is
recorded in the ledger as an evaluation on new data, never a look at the held-out rows.

The decision is recorded with its evidence (#83). Promoting or rejecting a challenger appends an entry to an
append-only log (never truncated): both runs, the criteria, the evaluation file's fingerprint, the rows compared and
excluded, every criterion's result, the decision and the user's reason exactly as written. Promotion is refused while
any criterion failed, unless the user overrides it and gives a reason, which is recorded as an override; it follows
the restore rule (#67), so a challenger trained before the data changed cannot be put in use. A promoted model's card
says how it came to be the model in use, with the reason. The reason is never sent to the language model: the card's
prompt is built from a fixed list of fields, which a test checks.

A promotion can be undone (#84). `POST /api/model/{id}/rollback` puts back the champion the last promotion replaced,
after checking its stored model against its checksum (#74) and by the restore rule (#67), and records the rollback in
the decision log with the user's reason. A promotion is rolled back once; without one there is nothing to roll back.

On the model page, *Replace the model in use* walks through it in the order that keeps it honest: pick a challenger
from the stored runs, set the deciding metric, the minimum improvement and any constraints, and fix them; only then
upload the labelled file; read each criterion with its evidence and the rows left out and why; promote (with an
override and a reason when a criterion failed) or keep the model in use; and see every decision, with a rollback after
a promotion. The walkthrough, which an end-to-end API test follows: train a champion when the data holds months 1-3;
month 4 arrives and a challenger trains on months 1-4; fix the criteria; evaluate both on month 5, which neither has
seen; promote; a rollback is then refused, because the old champion learned from data that is no longer the data.
There is no automatic promotion: the decision route, which a person calls, is the only place a run is put in use as
a promotion, and a test checks it.

### Where test information could reach a decision — an audit

Prompted by a roadmap review that made the rule explicit: *the final test set must never be used
to choose anything*. Every decision the model path makes was traced to the rows it sees.

**Fixed:**

- **The Train button chose its winner on the test set.** It fitted every candidate, scored each
  on the held-out rows and kept the highest — so the reported number was the best of several
  draws on those rows. The improvement loop had always avoided this; the plain train had not.
  Candidates are now compared on cross-validated folds of the training rows and the test set is
  opened once, for the winner. On a fixture where the honest run chose the random forest,
  flipping every test-set answer made the old code choose logistic regression instead; it now
  chooses the same model either way, and that is a test. The verdict's extra strictness for
  "best of several" is deliberately left in place: loosening a guard is its own decision, not a
  side effect of fixing what it guarded against.
- **A date-based split shuffled every fold inside the training rows.** The final test set was
  correctly the most recent rows, but model choice, tuning, the cut-off, the cross-validation
  spread and the learning curve all trained on later rows and validated on earlier ones —
  rewarding whatever exploits the future, the very thing the split exists to rule out. All of
  them now use forward-in-time folds. Those folds used to cut at row positions, so rows sharing a
  timestamp (daily data, records loaded in batches) could straddle a fold boundary exactly as they
  once did at the train/test cut; they now use a splitter that is handed the timestamps and moves
  every boundary to the nearest change of timestamp, so no timestamp is on both sides of any fold. With
  distinct timestamps it reproduces `TimeSeriesSplit` exactly. The exported script carries the same
  splitter (copied by source) for a calibrated date-split model.
- **Copies of training rows in the test set went uncounted.** The contradictory-labels check
  finds identical inputs with different answers; identical rows with the *same* answer on both
  sides of the split — questions the model has already seen answered — were invisible. They are
  now counted, shown on the results page and cautioned in the model card.
- **Copies of training rows in the test set can now be prevented, not just counted.** The plan
  offers "keep identical rows together" when exact copies exist (the model's inputs and the
  answer), pre-ticked because it guards against harm, with the count as evidence. Ticked, all
  copies of a row go to one side of a random split — stratified so the rarer class still reaches
  both — and the count of test rows seen in training is zero. It changes nothing when there are no
  copies, applies only to the random split (the others already keep their own units whole), is
  recorded as its own split rule in the test-set ledger, and the exported script carries the app's
  own splitting function so it cuts the same rows. The folds inside the training rows keep copies
  together too — model choice, tuning, the improvement loop, the cut-off and the diagnostics all
  receive the copy ids — because a row and its copy straddling a fold is the same leak one level
  down. Those grouped folds are stratified as far as the grouping allows (see the known limit
  below). Near-duplicates (one cell different) are not addressed.
- **`drop_outlier_rows` wasn't warned about** alongside the other fixes that read a statistic
  from the whole file before any split.
- **The app proposed fixes that leaked the test set into the training rows.** Filling blanks
  with a column's median, and capping or dropping outliers, compute their value over every row
  before any split. They were warned about but offered and, once approved, baked in — leaving
  the pipeline's own training-only imputer with nothing to do. With a target named, a card for a
  model input now comes out with no executable fix and says why ("Left for the model": the
  pipeline fills gaps from the training rows only); the prompt tells the model not to propose
  them and the code enforces it either way. Chat can still run them, with the warning. Sessions
  with no target are unchanged, and so is the target column's own handling.
- **A date-based split could cut a day in half.** The cut was a row count, so on daily data, or
  records loaded in batches, it usually fell mid-day: the model trained on part of a day and was
  tested on the rest, which is not predicting the future. The cut now moves to the nearest point
  where the timestamp changes (the larger training side on a tie), the result reports the
  fraction actually held out, `train_model.py` reproduces it, and a column where one timestamp
  holds more than half the rows is refused with the count rather than approximated. Forward-in-
  time folds inside the training rows still cut by row count; that is a separate issue (#21).
- **The cross-validation spread and the learning curve were scored with the test rows inside
  their folds.** They sit on the results page as the independent check on the test score, and
  were computed over training and test rows joined together. Both now use the training rows
  only; permutation importance still reads the test rows, because it explains the evaluated
  model and chooses nothing. On a small file the training-only spread is wider, which is the
  honest number. The learning curve was also the one fold-producing call that never received
  the grouping column, so a grouped run drew it from folds that scattered each customer; it
  does now. A test flips every test answer and asserts neither moves — under the old code the
  spread went from 0.013 to 0.054.
- **The plan's leakage suggestions read the test rows' answers.** Which columns to pre-untick as
  giving away the answer was measured over every labelled row. It is now measured on the training
  rows of the default split, and the plan says so; a file too small to split falls back to every
  row and says that instead. A test flips every held-out answer, on a file where doing so hides
  the leak from a whole-file check, and asserts the suggestions do not move.

**Known, and left as they are:**

- **A fix a user types in chat still runs from a whole-file statistic**, with the warning. That
  is deliberate: the app no longer *proposes* them, but an instruction is the user's call.
  Sessions that approved such fixes before this change carry the small leak, and so does a model
  trained after a chat fill: every run now lists, on its result, the applied whole-file fixes on
  columns it uses (undone ones and unused columns are left out), the card cautions with the
  operation and column named, and the results page says so in a line. Reading the action log
  adds a checkpoint read to each train, and a log that cannot be read is an empty one — training
  never depends on Redis for this.
- **The profiling-stage leakage cards still read the whole file.** The cards raised while
  cleaning, before any split exists, warn about a column that predicts the answer near-perfectly.
  They propose nothing that drops a column on its own, and no split exists yet to measure
  against, so they are left as a data-quality statement. The model plan's suggested exclusions —
  the ones that actually pre-untick a column — are the part that was fixed.
- **You can still look at the test set as often as you like — but the app now counts, and says
  so.** "Change a column, retrain, look" is selection on the test set by hand, and nothing
  automatic can stop a person. Every successful train and improvement is recorded in a ledger
  (per split rule, across data versions, never truncated). The first look is an independent
  estimate; the second and third carry a note that if anything was changed because of an earlier
  score this one is no longer independent; from the fourth the verdict's headline itself says
  the score is optimistic and points to new labelled rows. Nothing is blocked — a strict limit
  would make small files unusable. New labelled rows are the cleanest fresh holdout there is, so
  "Use this on a new file" records a check on a file's real answers as an independent evaluation
  of that model — only when there are enough labelled rows to judge, never for the same file
  twice, and never on rows the model was built from (matched on their inputs, so a revised label
  does not make an old row new). It is shown beside the original score, never in place of it, and
  does not use up the held-out rows.

  **A holdout sealed before the first look** is the answer when the held-out rows have been used
  up. Opt-in at plan time, and offered only when both held-out parts are big enough to be judged
  (on the churn sample 852 / 183 / 183; on a 300-row file with a 20% rarer class each part would
  hold 9 of the rarer class, so it is withheld with the reason). Training, development and sealed
  rows are 70 / 15 / 15, with every guarantee the ordinary split gives — whole entities, forward in
  time, copies together — holding between all three. The sealed rows are fixed by the data and the
  split rule alone, so nothing done while iterating can move them; only `finalise` scores them,
  once per data version, and a second model asking for the same rows is handed the stored result
  with the reason. A seal taken after looks says so. The exported script reproduces all three
  partitions.

### Using a session again

A session used to be single-use. Next month's export meant uploading it and approving every
fix again, and a trained model could only be used by writing Python against the downloaded
joblib. Now a finished session takes a new file — **Use this on a new file** from the export
or model page — and does everything it can with it:

- **Cleans it the same way.** The action log already describes the cleaning completely; undo
  depends on that. The same log runs against the new file.
- **With the statistics this session learned, not the new file's own.** `fill_median` on the
  new file fills with the *original's* median, and the outlier limits are the original's.
  Filling February's gaps with February's median would clean the new rows differently from the
  rows the model learned from. Those values are not stored: replaying the log over
  `original.csv` reads each one off the data as it stood at that step, and they are handed to
  the operation through an argument that neither the LLM nor chat can set.
- **Predicts every row** that survives, at the cut-off the model was reported at rather than
  `predict()`'s 0.50, with the derived inputs rebuilt and the columns aligned.
- **Accounts for every row.** The predictions file has every uploaded row, in order, with its
  prediction or the step that removed it. A row that silently vanishes breaks anyone joining
  predictions back onto their own data.
- **Says whether the new rows look like the training data.** PSI per input against the
  training deciles, the share of values outside the training range, the share of categories
  the model never saw. Below 30 rows it declines to judge, and each column is judged on its own
  filled-in values too: a column that is 95% blank in a 500-row file has 25 values to go on, so it is
  reported as not judged, with the counts, and left out of the verdict (the headline names it). How
  often a column is blank is compared as well -- a column that stops being filled in has drifted as
  surely as one whose values moved -- and a derived input such as a text length, which is never blank,
  is judged on its source column's blankness. With thirty inputs a few cross the conventional PSI 0.1
  by chance on a moderately sized file, so a fresh sample from the very same population came back
  "shifted" in 15 of 20 tries; each column now also has to clear the PSI that chance reaches for
  samples of its sizes (simulated from the training distribution, at a 5% error rate spread across all
  the columns compared), and the same twenty samples now come back "similar" in 19, while a real shift
  in one column is still caught. The convention stays as a floor on how much a column has to move, the
  page shows both numbers, and the headline says how many inputs moved more than chance explains. A model scores whatever it is given and never notices
  when it is extrapolating; this is the app saying so for it.
- **Checks itself when it can.** If the new file carries real answers, it reports how the model
  did on them against how it did when built — with the same too-few-rows rule as the verdict.

**And outside the app, `clean.py`.** `train_model.py` let someone rebuild the model without
the app; the cleaning behind its training data had no equivalent. The export now includes the
session's cleaning as a script, one commented block per applied fix, with every learned value
written in as a literal. Run on the original upload it reproduces the cleaned file; run on a
later export it cleans it exactly as the app's "use this on a new file" does. A test runs it in
a subprocess over a log that exercises all nineteen operations and compares the output with
the app's, byte for byte, on both the original and a changed file.

A column the new file lacks is skipped with the reason rather than failing everything else; the
target being absent is expected, and said to be. A missing model input is refused by name, all
of them at once.

Tried on the churn sample, trained on the first 900 rows and applied to the remaining 318:
every row came back, 316 predicted and 2 dropped as duplicates with that reason, drift was
judged stable, and the model scored 0.785 AUC on the later rows against 0.749 when built.

### Cross-cutting

- **Accounts (#154, #155, #156; ADR 0005).** Email and password sign-in, required by default
  (`ACCOUNTS_REQUIRED`). Users, sign-ins, email tokens and session ownership live in one SQLite
  file (`DATA_DIR/accounts.db`). Passwords hashed with scrypt; the sign-in is an `HttpOnly`,
  `SameSite=Lax` cookie (`Secure` outside development) whose value is stored only hashed; every
  state-changing API request also needs `X-Requested-With`. Ten failed sign-ins per email and per
  address in 15 minutes, then refusals. The access check on every session router asks one thing:
  does the signed-in user own this session? Anyone else gets 404. `test_route_access.py` calls
  every API route signed out and as a stranger. Email (verification, password reset) over any
  SMTP relay, links built from `PUBLIC_BASE_URL`; without SMTP nothing is sent and, in
  development only, the link is logged. Frontend: sign-in, sign-up, forgot/reset password,
  email confirmation, account settings, a server-side projects page, a guard on every tool page
  that returns you where you were (only to paths on this site), and a header menu. Admin
  commands: `python -m app.manage create-user | reset-password | list-users`. A project kept
  before accounts can be claimed once with its old key. The rest of the test suite runs with
  accounts off so the token model stays covered; the HTTP end-to-end journey runs in both modes.
  Not built: sharing a project between accounts, roles, single sign-on, two-factor sign-in.

- **Dataset versions.** The session's data is rewritten in place — by the cleaning run, by undo,
  by a chat instruction — so nothing stable existed to attach a model, a test-set look or an
  export to. Each state now has a numbered version in the session's meta sidecar, with the full
  content hash, the row and column counts, when, and what produced it. A step that changes
  nothing adds nothing, and an undo that lands on an old state is recorded as a new version, so
  the history stays chronological. `GET /api/session/{id}` returns them.
- **Session access tokens.** Knowing a session id isn't enough to read its data. Issued at
  upload, only the hash stored, required on every session-scoped request. Required by default
  (#113): `APP_ENV` used to default to development, which turned them off, so a hosted instance
  that forgot to set it served everything to anyone holding an id. Unset now means production;
  development is switched on explicitly by `.env.example` and `docker-compose.yml` for the local
  setup, and the app logs a warning at every start while tokens are off.
- **Threat review (#114).** `docs/security/threat-model.md`: assets, attackers, six trust boundaries, ten risks, each
  with an experiment run on 16 October 2026 and its outcome. Fixed, each with a test that fails without it: a session
  id of `.` or `..` reached the file system (with a `meta.json` in the uploads folder, deleting session `.` removed
  every session); unknown session ids created empty folders without a token; the operation parser cut values at an
  escaped quote and kept unknown parameters (now parsed with `ast`, literal keyword values only); the cleaning
  script's case template now checks its value itself. A live prompt-injection test with Groq (`openai/gpt-oss-120b`)
  held: no harmful fix proposed, the target untouched, the report prose unsteered. Anthropic was skipped, not passed
  (no key on the machine used). Groq's old default model is retired; the default is now `openai/gpt-oss-120b`.
  Follow-ups: #122, done -- file-derived text sits in `<file_data>` tags in every prompt, the tags cannot be closed
  from inside, and each system prompt says the tagged text is data; rerun with Groq, all six cards held and kept their
  operations. #123, done -- optional limits for a hosted instance, off by default: work per client per minute,
  disk per project (over it new work is refused, nothing deleted), unfinished jobs per project (`api/limits.py`).
- **Long work as jobs (#103).** Training, the improvement search and applying a model run as jobs: a folder per job
  under the session (`job.json`, `events.jsonl`, a claim file created exclusively, a heartbeat). `JOB_RUNNER=inline`
  (default, and the tests) runs them in a thread of the API; `worker` queues them for `python -m app.worker`, a
  fourth container under Docker Compose, so restarting the API does not lose a search. Progress is read from the
  events file, so a page that drops its stream reconnects (`/jobs/{id}/stream?after=N`, up to three tries) and a
  reload picks a search up from its first event. A worker that dies leaves a stale heartbeat and its job is marked
  interrupted; inline jobs a restarted API was running are marked interrupted at start-up. Refusals still happen in
  the route, before any job is written, and a job's failure answers with the same status and code the route did.
- **One retention sweep at a time (#105).** Each pass takes a lock file in `UPLOAD_DIR` (exclusive create, with an
  expiry so a dead sweeper's lock is broken by an atomic rename only one process can win), so several API processes,
  or an API and a worker, never sweep at once. Under `JOB_RUNNER=worker` the worker sweeps and the API does not; the
  single-container setup keeps its in-process sweep. A worker that cannot reach Redis skips the pass rather than
  remove files whose checkpoints it could not delete.
- **An interrupted search carries on where it stopped (#104).** Every cross-validation, settings search and
  importance measurement of a search job is journalled (JSON, in the job's folder). When the job's runner dies, the
  job that resumes it runs the loop again from the top with the journal in replay: each call whose arguments match the
  next recorded one -- the estimator's full parameters, the training rows hashed, every option -- returns its recorded
  result without fitting, so the finished rounds take seconds and the loop makes the same decisions. The first call
  that differs switches replay off, and a journal for different data is never replayed. The test: a search
  interrupted after round 2 resumes and ends with exactly the uninterrupted run's model, settings, score and trail.
  The page follows the new job, the trail says the search was resumed and how much was restored, a time limit counts
  the time already spent, and a job that dies three times is left interrupted rather than looping.
- **Projects kept until deleted (#120).** A session its owner chose to keep, named, never swept, deleted only by its
  owner (every file and the Redis checkpoint). Its token is always required, even in development mode, can be
  rotated, and is shown once; the browser lists kept projects from `localStorage`. Checkpoints no longer expire on
  their own: the sweep deletes a session's checkpoint with its files. The local-disk implications (unencrypted at
  rest, deletion is not secure erasure, backups keep copies) are in `docs/security/local-storage.md` and the README.
- **Starting on an empty Redis (#141).** The backend and the worker both create the checkpoint search indexes when
  they start. On an empty Redis they could do it at the same moment, and the slower one was told the index already
  existed and failed startup (seen once in CI). That one error now makes setup run again, up to three times; any
  other setup error still stops startup.
- **A production setup (#142).** `docker-compose.prod.yml` builds the frontend once and serves it with nginx, which
  also passes `/api` and `/health` to the backend (one origin, no CORS). Tokens are required, nothing reloads or is
  bind-mounted, the services restart on failure, and only nginx's port is published. The backend reads the client
  address from nginx, so the per-client rate limit does not count everyone as one client. CI's `compose-prod` job
  checks a deep link, an upload over 1 MB, a request refused without a token, and training through the worker.
  TLS is not included: the README says to put an HTTPS proxy in front.
- **Retention.** Files deleted 24 hours after last use, swept hourly in-process. "Use" now includes reading (#118):
  a session's Redis checkpoint has its expiry refreshed on every read, while its files aged only by writes, so a
  session that was only viewed could keep its checkpoint and lose its files, and then half the routes worked and
  the downloads failed. The guard on every session route touches an activity marker (at most once a minute), and a
  session whose files are gone gets the same "Session expired" answer from every route.
- **Uploads bounded by shape, not only bytes (#115).** A 50 MB file can still hold hundreds of thousands of columns or
  one enormous cell, enough to exhaust memory in parsing, profiling or one-hot encoding. Every uploaded file (the
  upload, an application, an evaluation file) is refused with a 413 and a message naming the limit when it has more
  than `MAX_COLUMNS` columns (1,000; checked from the header before parsing), `MAX_ROWS` rows (2,000,000) or a cell
  longer than `MAX_CELL_CHARS` characters (32,767, Excel's own limit, with the column and row named). The shipped
  samples are well within them, which a test checks.
- **CSV downloads a spreadsheet cannot run (#112).** A text cell from the uploaded data that begins with `=`, `+`,
  `-`, `@`, a tab or a carriage return is read by Excel or Sheets as a formula (CSV injection). Every CSV download --
  the cleaned file, the bundle's copy, an application's cleaned and predictions files -- writes such cells with a
  leading `'`, the OWASP guidance; a plain number, negative or not, is never touched. Only on the way out: the files
  the app reads itself stay exact. The audit report says how many cells the download escapes, the export page says
  why, and `clean.py` explains why its own output (a model's input) is written as the data is.
- **Light and dark**, following your OS until you use the toggle.
- **A reload doesn't redo work.** Reloading the Review page used to re-profile the file and
  rewrite every suggestion card; it now replays the saved cards, and a session that has
  already been cleaned points you at the cleaning page instead.
- **Reproducible installs.** Dependencies are bounded above as well as below, at the versions
  the tests pass against. Dependabot proposes moving the bounds forward weekly (#109), for pip, npm and the CI
  actions, one grouped PR per ecosystem that CI validates. ydata-profiling was removed: its output was never read, and on a
  current install it could not even be imported.
- **Degrade, don't crash.** A failed LLM call, an operation that can't run, a PDF that won't
  render — none of these end a session that already touched your data.
- **Request ids (#110).** Every request gets an id -- the caller's `X-Request-Id` when it is a plain token, a new one
  otherwise -- carried on every log line logged while it is handled (worker threads included), returned in the
  `X-Request-Id` header and put in every error body as `request_id`, including an unexpected 500's, whose log line
  carries the same id. `LOG_FORMAT=json` writes one JSON object per line for a log collector.
- **Errors that say what to do, never what broke inside (#111).** Every route answers a failure with the
  documented `{error, detail, code?, request_id}` shape. A failure nobody anticipated -- in training, the search
  (blocking or streamed), applying a model, opening the sealed holdout, applying one fix, checking the export --
  tells the user it stopped unexpectedly and gives the request id to quote, never the exception's own text, which
  is logged under the same id. FastAPI's own validation errors now take the same shape too, with readable text: the
  page used to receive a list of objects where it expected a sentence. Failures the app anticipates (an operation
  that cannot run, calibration that cannot be fitted) still explain themselves in words the user can act on.
- **`docker compose up` checked in CI (#117).** A `compose` job builds both images, starts the stack and waits until
  every service's healthcheck passes, uploads a sample file, and tears down, printing the logs if anything fails.
  The backend's healthcheck uses a new readiness endpoint, `GET /health/ready`, which answers 503 naming what is
  missing unless Redis answers and the graph was built; `/health` stays a constant liveness check. The frontend
  waits for a ready backend and has a healthcheck of its own.
- **Benchmarks (#107).** `backend/scripts/benchmark.py` times profiling, a plain train and the improvement loop
  (fixed budget) on synthetic files of 1,000, 10,000 and 100,000 rows by 20 columns, writes the timings as JSON, and
  given an earlier run's file reports every timing more than 30% slower than expected. Each run also times a fixed
  reference workload, and the baseline is scaled by how fast that ran, because CI runners of the same image differ in
  speed (on 9 November 2026 every timing was 45-104% slower on the same commit). A separate `Benchmark` workflow runs
  it weekly and on demand -- never on a push, since a timing is not a pass or fail for a change -- compares with the
  last successful run, puts the table on the run's page, and warns about slower timings without failing the run.
- **Accuracy benchmark (#124).** `backend/scripts/accuracy_benchmark.py` scores the app against a constant
  predictor, a 500-tree random forest, plain histogram gradient boosting and FLAML (same machine, same time budget)
  on 24 tasks of the OpenML AutoML Benchmark with their official folds and AMLB's metrics (AUC, log loss, RMSE).
  Fourteen tasks are for development; ten are held out and never used to choose a default, and 28 TabArena tasks
  (`--suite tabarena`) are all held out. It reports normalised scores (0 the constant predictor, 1 the forest; mean
  and median), average ranks, the improvement loop's wins and losses, the Brier score, and whether any of it is more
  than chance (Friedman test, Nemenyi critical difference with a diagram, Holm-corrected Wilcoxon tests). An
  `Accuracy benchmark` workflow runs it weekly, never on a push, and marks every task where the app fell by more than
  0.1 since the last run. First results (4 November 2026, 2 folds, 120 s): the app is level with the forest (median
  1.00) and a little behind FLAML (1.04); average ranks FLAML 2.21, the app 2.94, the forest 3.46, gradient boosting
  3.62, and only the constant predictor is told apart from the rest. It found #126 (both forests silently dropped
  out on targets coded 0/1, fixed), #131 (the improvement loop kept nothing on any task; measured, its bar is not
  the reason: paired fold differences are barely tighter and accept the same changes, and what it rejects is within
  noise, so the rule was kept) and #132 (probabilities for more than two classes were chosen by accuracy and fell
  well behind FLAML's in log loss; now chosen and tuned by log loss, shown as a positive number, lower is better:
  mean test log loss on the four development many-class tasks 0.629 to 0.539, FLAML 0.506; the diagnostics charts
  stay in accuracy). The 28 TabArena tasks (19 November 2026, on a 4-CPU GitHub runner, after #132): the app
  is level with the forest and gradient boosting (median 1.015 against 1.000 and 0.998) and behind FLAML (1.036)
  beyond chance (Wilcoxon p = 0.0005; 1 win, 8 ties, 19 losses). Its Brier score is the worst of the four real
  systems (0.151 against 0.121-0.127), and on MIC its log loss is worse than predicting the class shares (#140): fully grown trees give the true class
  a probability of exactly 0 on a few rows, and balanced class weights add a smaller distortion. The plain train now
  says when no candidate beats guessing on its folds (`selection.chance_note`, on the results page and in the model
  card); the model settings
  were kept. Dropping the class weights improved log loss on the development tasks (-0.016 over 40 folds, SE 0.003)
  but cost rare answers (cmc's rarest class found 35% of the time instead of 59%); larger leaves and calibration
  helped only cmc and cost 1.5 to 2.8 times the fits. MIC itself is not fixed.
  Details in `docs/benchmarks/README.md`.
- **Cleaning benchmark (#125).** `backend/scripts/cleaning_benchmark.py` injects problems whose every cell is known
  into six of those tasks (blanks, outliers, numbers as text, capitals, spaces, mixed dates, duplicates), as REIN and
  CleanML do. It scores what the profiler finds against what the clean file already shows, then how much model score
  the fix each finding implies wins back. Results (13 November 2026, 18 runs): every injected problem was found, with
  2 false alarms among 113 findings. Where the problems cost score (vehicle, house_prices_nominal), the fixes won back
  about 60% of it. On credit-g, churn and abalone they cost nothing measurable. On car the loss stayed: blanks there
  destroy information no fill can recover. Details in `docs/benchmarks/cleaning.md`.
- **Real-error benchmark (#127).** `backend/scripts/real_errors_benchmark.py` scores detection and repair cell by
  cell on five datasets whose errors people made, with hand-made clean versions (Raha and Baran: hospital, flights,
  beers, rayyan, movies_1). What the profiler flags is mostly right where its kind of problem exists (every number
  stored as text, three in four capitals findings), but it sees 6% to 47% of the damage: most real errors are typos
  and well-formed wrong values. It found #129 (the capitals fix re-cased correct values) and #130 (times of day
  erased as dates); with both fixed, the fixes overwrite 161 correct values instead of 7,937. Flagged outliers were
  never errors in these files (0 of 112). Details in `docs/benchmarks/real-errors.md`.
- **Robustness benchmark (#128).** `backend/scripts/robustness_benchmark.py` trains on a clean file, then scores messier
  new files through the app's own route for a new file (validation, coercion, the pipeline), as Jenga does. It records
  how far the score falls, whether the app warned, and whether scoring failed. Results (13 November 2026, 81 runs):
  scoring never failed, and the app named every corrupted column in 80. The typical fall is small (median 1-3%),
  except for outliers (27%). Values 10-1000 times too big are scored as they are (abalone's error went from 2.3 to
  about 2,600). Since #133 a value beyond the training range by more than half its width is reported as far outside
  it, with the row's prediction called not reliable (never clipped). Padded or re-cased text was treated as a category the model never saw; since #134 a value that
  matches exactly one training category apart from spaces or capitals is scored as it, and reported. Details in
  `docs/benchmarks/robustness.md`.
- **Accessibility pass (#101).** axe runs in the frontend suite on the Upload, Review, Clean, Model, Apply and
  Export pages and on the model results, and found real problems, now fixed: the app had no landmarks (the pages
  now sit in `<main>`, the theme toggle in `<header>`); card titles were `<h3>` straight under the page's `<h1>`
  (now `<h2>`); three tables had an empty corner header; the upload's file input had no accessible name. A token test
  checks every text-on-background pairing against WCAG AA in both themes -- axe cannot measure contrast in jsdom --
  and three light-theme pairings failed (grey helper text on the muted background, red error text, text on red
  fills); those tokens are darker now. A change beyond the noise in the run history now says so in words as well as
  colour, a kept round says "kept", and the live search announces one short line per finished round instead of the
  whole card on every update. The keyboard-only walkthrough of the running app (16 October 2026,
  `docs/accessibility/keyboard-audit.md`) found and fixed what jsdom cannot see: data-table headers that opened on a
  click only, thirteen indistinguishable "Approve" buttons, focus left on `<body>` after every navigation and every
  finished training, unnamed groups of choices, twelve buttons all named "Show table", unannounced progress and
  errors, a drop zone that announced nothing, and buttons relying on the browser's faint default focus ring. Not done:
  a test with a real screen reader (#121).
- **Static checks in CI (#116).** A `backend-static` job runs `ruff check app` (syntax errors and pyflakes) and
  `mypy app` at mypy's default strictness. Starting it found four unused imports and placeholders and 167 type errors,
  mostly annotation noise on dict-heavy code; the recent modules were fixed and 22 older modules are a documented
  baseline in `pyproject.toml`, unchecked until each is fixed. New modules are always checked.

---

## Tested against something it was never designed for

Run against the RSNA Knee Abnormality Detection competition data (7 August 2026) — deliberately
hostile input: 4,407 studies, twelve simultaneous targets, free-text radiology reports in five
languages, and the actual signal in 570 GB of DICOM images. The tool cannot enter this
competition, and the useful question was never whether it could. It was **what the tool claims
when it is out of its depth.**

It claimed too much. Three defects, all now fixed and pinned by tests:

- **The readiness verdict didn't bind.** `assess_readiness` returned `blocked` — 4,349 of 4,407
  rows had no label — and the training route, which never asked, fitted on the 58 that remained
  and reported the result as **useful**. The app's central claim is that it will say no; it said
  no and then proceeded anyway.
- **"Enough rows" counted rows it could not learn from.** It reported *"4,407 rows, comfortably
  above the 50 needed"* directly above a check reporting 4,349 rows with no answer. Both read
  the same frame; only one described what would be trained on.
- **The noise floor was capped at 0.75.** `min(0.75, ...)` sounds cautious and is the exact
  opposite: the formula raises the bar precisely when evidence is thinnest, so a ceiling only
  ever fires on the smallest test sets and *lowers* it there. On twelve test rows it pulled the
  threshold from 0.79 down to 0.75, and AUC 0.89 sailed through as a real finding.

Two data-quality findings in the competition data itself, both inside five minutes:
`Fluid_Sensitive` and `Fat_Suppression` are documented as independent sequence properties and
are **byte-identical across all 24,371 series**; and a de-identification find-and-replace turned
`1.` into `intact` in 87 reports, so *"a 1.3 cm bone cyst"* reads *"a intact3 cm bone cyst"*.

What the tool genuinely cannot do here, stated plainly: twelve targets at once (one target per
session), images, and free text as a *feature* — the `Report` column was dropped as an
"identifier" because nearly every value is distinct, which reaches the right action for the
wrong reason and discards the most informative column in the file.

## Deliberately not built

- **The `conversational_loop` graph node** stays an unwired stub. Chat is served by
  `POST /api/chat` instead: the graph has already completed by the time you're chatting, and
  re-entering it per message would re-run profiling for nothing.
- **ChromaDB and Great Expectations.** Both appear in the original tech-stack table, but no
  agent spec or workflow node ever gives them a job.

---

## What's next

**The work is tracked as GitHub issues.** The roadmap issue
([#1](https://github.com/harshiit-rana/dataclean-ai/issues/1)) lists 117 scoped issues across
seven workstreams and five milestones -- Evaluation Integrity, Statistical Reliability, AutoML
Improvements, Reproducibility, Production Readiness -- with priorities, sizes, dependencies and
a recommended order.

**Milestone 1, Evaluation Integrity, is built** (23 issues): the evaluation protocol is decided in
[`docs/decisions/0001-evaluation-protocol.md`](docs/decisions/0001-evaluation-protocol.md) — what
counts as a look at the test set, how looks are counted and what happens as they accumulate
(warn, never block), and where an honest fresh holdout comes from — and implemented: dataset
versions, the look ledger, the reuse rules and the labels that show them, a sealed final holdout,
new data as a fresh evaluation, copies and timestamps kept on one side of every split, leakage
checks and diagnostics off the test rows, whole-file fixes no longer proposed for a model input
(with training-only clipping instead), a property suite that flips every held-out answer, and a
whole-session HTTP test. Statistical Reliability — confidence intervals first — is next.

**Is the multiple-candidate correction still needed? (decided 16 October 2026: keep it, #35).** The verdict raises the AUC bar
with the number of candidates trained, which compensated for reporting the best of several test-set draws. A
simulation (`backend/scripts/simulate_verdict_correction.py`) shows that choosing on training folds leaves the test
AUC close to a single draw, but that relaxing the correction would find only about 2 more of 48 weak-signal datasets
while raising the pure-noise false-positive rate from about 3% to about 11% in those runs. The recommendation, in
[`docs/decisions/0002-multiple-candidate-correction.md`](docs/decisions/0002-multiple-candidate-correction.md), is to
keep it, and the owner accepted that: the bar is unchanged. The note also records that on 30 test rows a lucky
noise run can be called "useful" because the noise bar sits above the 0.70 cut-off; that was decided separately (#119):
no "useful" verdict on fewer than 60 test rows.

**What a model family must meet to join the registry (accepted 16 October 2026, #52).** The criteria in
[`docs/decisions/0003-model-registry-criteria.md`](docs/decisions/0003-model-registry-criteria.md): eight criteria (it
fits the pipeline, reproduces from the exported script, is reproducible, respects the folds, is affordable, has a small
curated search space, can be explained, and earns its place on evidence after the verdict's candidate correction is
counted) and the current decisions under them: Extra Trees accepted (#53), gradient-boosting libraries deferred because
`HistGradientBoosting*` covers the same family without a new dependency, SVM, k-NN and Naive Bayes not planned, and
neural networks deferred. Deferred is not abandoned: a dedicated deep-learning engine can come later, held to the same
reproducibility, validation and evaluation standards, once the platform work (#102) gives it background jobs and
durable storage. No dependency is added without a clear reason.

**Platform architecture (decided 16 October 2026, #102).** Option (b), in
[`docs/decisions/0004-platform-architecture.md`](docs/decisions/0004-platform-architecture.md): a project is a session
its owner chose to keep, kept until explicitly deleted, protected by its token (32 random bytes, only the hash stored,
always enforced on a kept project) and, at the time, with no user accounts (added later: ADR 0005). Storage stays one configurable folder (`UPLOAD_DIR`),
unencrypted at rest, which the record states plainly. Long work becomes jobs recorded on disk, run inline or by a
separate worker container, so a search survives an API restart and an interrupted one resumes from its last round.
The work is #120 (projects), #103 (jobs), #104 (resume) and #105 (the sweep), then the threat review (#114).

The direction below is unchanged; the issues are its concrete form. The end state is an
*honest* AutoML — not a button that hands back a leaderboard score, but a system that takes a
raw file to a working model, and an honest answer about whether it works, while showing its
working at every step. Roughly in order of how much they'd be worth:

- **More recipes, same contract.** Interaction and ratio features; target encoding done
  leakage-safely inside the fold; automatic feature *selection* judged the way every other
  round is. Each one still has to be a declared recipe the export can rebuild.
- **Ensembling and stacking**, so "best of six" becomes "best combination of six" — with the
  same rule that a combination has to beat the incumbent by more than the folds disagree.
- **Calibration for more than two answers, and inside the improvement search.** Calibration is
  an action now (below), but only for a two-class target, and the search itself still ranks
  uncalibrated models.
- **Free text as a real feature.** Length is a proxy. Embeddings would make the RSNA `Report`
  column usable rather than merely correctly described.
- **Several targets in one session.** The RSNA data had twelve; the app does one.
- **Time-series awareness** beyond a date-ordered split: lags, rolling windows, and the
  honesty about horizon that goes with them.
- ~~**A job queue**, so a long search survives a restart.~~ Done (#103): jobs on disk, run inline or by a worker
  container. The retention sweep left the app process too (#105).
- **Accounts and a session history**, which today is a deliberate scope choice rather than an
  oversight.
- **Deployment artifacts beyond a joblib**: a scoring endpoint, an image, a batch script —
  and eventually the whole pipeline as a scheduled, re-runnable object you can point at next
  month's file.

The constraint that governs all of it: **every automated step has to be explainable,
approvable and reproducible outside the app.** A recipe the export can't rebuild is a model
trapped here; the only score worth printing is one nothing was selected against; and any
capability that would let the tool sound more confident than its evidence supports doesn't get
built.

---

## Known limitations

- **Column importance favours columns with many categories.** Coefficients are summed across a
  column's one-hot categories, so twelve small noise coefficients add up to something that
  looks important — that is how `last_name` ranked second on the churn sample. Permutation
  importance (shown when the deeper diagnostics run) does not have this bias and is the one to
  trust when the two disagree.

- **The improvement loop is slow by nature.** It fits a model many times over. Sized to run
  behind a button — twelve draws per search, families more than 0.05 behind the leader skipped —
  but it's still tens of seconds on a few thousand rows, and the derived-inputs round adds a
  further cross-validated fit on top. It now streams, so the wait is visible, but it isn't
  shorter.
- **A search can't be cancelled.** Closing the page stops listening, not searching: the worker
  thread runs to the end and saves its result. That is deliberate — it is what keeps a closed
  tab from losing a minute of fitting — but a second search started meanwhile runs alongside
  it, and whichever finishes last is the one saved.
- **A derived input is only as stable as its source column.** A date that starts arriving in
  a different format, or a text field that stops being filled in, changes the inputs a model
  was fitted on. When a session is applied to a new file the drift check compares the derived
  inputs along with the rest, so a shift shows up there -- but only when someone runs it.
- **No account system.** Sessions are ephemeral and access tokens are per-session. This is a
  deliberate scope choice, not an oversight — but it means there's no "my past sessions" view.
- **Single-process.** Fine for the intended use; a multi-worker deployment would need the
  retention sweep moved out of the app process.
- **A grouped split is stratified only as far as the grouping allows.** Keeping an entity whole
  and balancing the classes across folds are competing demands, and splitting the entity is the
  one that inflates the score — so grouping wins. Classification folds inside a grouped split (and
  the cross-validated spread and the learning curve) now use `StratifiedGroupKFold`, which balances
  the answers within that constraint: on forty customers and a 10% positive rate the positive rate
  varies less across folds than it did with the plain `GroupKFold`, and no fold lacks the rarer
  answer. But when the rare answer is concentrated in a few large groups no assignment can balance
  it, and a fold can still be thin; the fold spread shown next to the score is where that shows
  up. Regression still uses `GroupKFold`.
