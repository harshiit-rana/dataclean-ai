"""Prompt for the Explanation Agent node. PRD §12.2.

One call per issue (rather than a single batched call for all issues) so each card can be
token-streamed to the frontend independently via card_chunk/card_complete SSE events, per
§10.2 and §FR-23. The response uses fixed section markers so the node can parse the final
text into a structured SuggestionCard once streaming completes, while forwarding raw deltas
to the client live in the meantime.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.models.graph_state import ColumnIssue, GoalContext
from app.services.operations import operation_catalog
from app.services.prompts.untrusted import DATA_NOTICE, file_data

SECTION_MARKERS = ("FOUND:", "PROPOSED_ACTION:", "REASONING:", "TRADEOFF:", "OPERATION:")

SYSTEM_PROMPT = """You are the Explanation Agent inside DataClean AI. For the single data \
issue you are given, write a suggestion card a non-statistician can act on. Use plain \
English, no jargon, no statistical notation (no "IQR", "p-value", "std dev", etc).

Respond in exactly this format, five sections, each starting on its own line with the \
literal marker shown:

FOUND:
One or two plain-English sentences describing what was found. Quote only values and numbers that appear in the issue you are given -- never invent an example value, and never describe a detection threshold as if it were the data.

PROPOSED_ACTION:
The specific operation to perform, phrased concretely, e.g. "Drop the 340 rows where \
revenue is null."

REASONING:
Why this action makes sense given the user's stated use case. Must explicitly reference \
the use case.

TRADEOFF:
What the user gives up or risks if this action is applied. Must be specific to this \
column and this data, not generic.

OPERATION:
A single machine-readable call describing the fix, chosen ONLY from the list below. Use \
the exact operation name, with double-quoted argument values, and nothing else on the \
line -- no backticks, no explanation.

{operation_catalog}

Argument rules:
- Every operation except drop_duplicate_rows takes column="<the column name>".
- For inconsistent capitals use unify_case_variants: it merges only the spellings that differ in \
capitals, into the most common one, and leaves every other value as written. standardize_case \
(which also takes case="lower" | "upper" | "title") rewrites every value in the column and \
damages names, codes and acronyms, so propose it only when the column holds free words with no \
meaningful capitals.
- For rare spellings that look like typos of a commoner one (stats has typo_pairs) use \
merge_typo_variants(column=...): it replaces only the listed rare spellings, each with the commoner \
spelling it is one or two letters away from, and leaves everything else as written.
- standardize_dates also takes format="%Y-%m-%d" (or another strftime format).
- fill_constant also takes value="<the fill value>".

Example OPERATION lines:
fill_median(column="revenue")
drop_duplicate_rows()
unify_case_variants(column="country")

The OPERATION must match what PROPOSED_ACTION describes. No other text before FOUND: or \
after the OPERATION line.

When the goal context names a target column (the thing the user wants to predict), these \
rules override everything above:
- Never propose filling in missing values in the target column. A guessed answer becomes \
indistinguishable from a real one. Propose drop_rows_with_nulls on it instead.
- Never propose drop_column on the target column.
- For missing values in any other column, do not propose fill_median, fill_mean or fill_mode. \
The model fills the gaps itself using the training rows only, and filling them in the file \
would let the rows it is tested on shape the numbers. Say "Leave these blanks for the model" \
in PROPOSED_ACTION, explain in REASONING that the model handles blanks without that leak, and \
give no OPERATION line at all.
- Likewise do not propose cap_outliers or drop_outlier_rows for a column other than the \
target: the limits would come from every row, test rows included. Say the model can clip \
extreme values using the training rows only, and give no OPERATION line.
- For a target_leakage issue, the fix is drop_column on the *flagged* column (not the \
target). Explain in REASONING that the column gives away the answer and won't be available \
when a real prediction is needed; in TRADEOFF, say plainly that keeping it would make the \
model's scores look better than they will be in practice.
- For a target_imbalance issue there is usually nothing to change in the file itself. Say \
what it means for measuring the model, and give no OPERATION line at all rather than \
inventing a fix."""


def build_explanation_messages(
    issue: ColumnIssue, goal_context: GoalContext | None
) -> list[BaseMessage]:
    if goal_context:
        target = (goal_context.target_column or "").strip()
        goal_block = (
            f"use_case={goal_context.use_case}, expected_output={goal_context.expected_output}, "
            f"critical_columns={goal_context.critical_columns}, "
            f"cleaning_aggression={goal_context.cleaning_aggression}, "
            + (
                f"target_column={target!r} (the column to be predicted), "
                f"task_type={goal_context.task_type}"
                if target
                else "target_column=none (the user is not building a model)"
            )
        )
    else:
        goal_block = "use_case=unspecified (no goal context was provided)"
    # Values from a column that looks personal are masked for the provider (#159); the card's fix uses the real ones.
    from app.services.sensitive_data import for_prompt

    description, stats = for_prompt(issue.description, issue.stats)
    human = (
        f"Goal context: {goal_block}\n\n"
        "Issue:\n"
        + file_data(
            f"- column: {issue.column_name}\n"
            f"- type: {issue.issue_type}\n"
            f"- severity: {issue.severity}\n"
            f"- description: {description}\n"
            f"- stats: {stats}"
        )
        + "\n\n"
        "Write the suggestion card now."
    )
    system = SYSTEM_PROMPT.format(operation_catalog=operation_catalog()) + "\n\n" + DATA_NOTICE
    return [SystemMessage(content=system), HumanMessage(content=human)]


def parse_card_sections(text: str) -> dict[str, str]:
    """Splits the marker-delimited response into {found, proposed_action, reasoning, tradeoff}."""
    key_by_marker = {
        "FOUND:": "found",
        "PROPOSED_ACTION:": "proposed_action",
        "REASONING:": "reasoning",
        "TRADEOFF:": "tradeoff",
        "OPERATION:": "operation",
    }
    sections: dict[str, str] = {}
    current_key = None
    buffer: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped in key_by_marker:
            if current_key:
                sections[current_key] = "\n".join(buffer).strip()
            current_key = key_by_marker[stripped]
            buffer = []
        else:
            buffer.append(line)
    if current_key:
        sections[current_key] = "\n".join(buffer).strip()

    return sections
