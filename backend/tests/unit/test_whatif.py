"""What-if: compare the fixes for one finding before applying any (#165)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.graph.nodes.cleaning_agent import _with_chosen_fix
from app.main import app
from app.models.graph_state import GoalContext, GraphState, SuggestionCard
from app.services import whatif


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "spend": [10.0, 12.0, None, 11.0, 13.0, None, 9.0, 300.0, 12.0, 10.0],
        "plan": ["a", "b", None, "a", "a", "b", "a", "b", "a", "a"],
        "churned": ["no", "no", "yes", "no", "no", "yes", "no", "no", "yes", "no"],
    })


def test_each_alternative_is_run_on_a_copy_and_the_file_is_untouched():
    df = frame()
    before = df.copy()
    found = whatif.simulate(df, "spend", "missing_values", target="churned")
    pd.testing.assert_frame_equal(df, before)
    by_op = {a["operation"]: a for a in found["alternatives"]}
    assert set(by_op) == {"fill_median", "fill_mean", "fill_mode", "drop_rows_with_nulls"}
    assert by_op["fill_median"]["rows_dropped"] == 0 and by_op["fill_median"]["values_changed"] == 2
    assert by_op["drop_rows_with_nulls"]["rows_dropped"] == 2 and by_op["drop_rows_with_nulls"]["values_changed"] == 0
    # Both dropped rows were churners: the balance shift is what the panel has to show.
    assert by_op["drop_rows_with_nulls"]["answers_kept"]["yes"] == {"before": 3, "after": 1}
    assert by_op["fill_mean"]["after"]["mean"] != by_op["fill_median"]["after"]["mean"]
    assert found["before"]["missing"] == 2 and len(found["histogram_before"]) == whatif.HISTOGRAM_BINS


def test_numeric_fixes_are_not_offered_for_text():
    assert whatif.alternatives_for("missing_values", frame()["plan"]) == ["fill_mode", "drop_rows_with_nulls"]


def test_the_column_being_predicted_is_never_filled():
    assert whatif.alternatives_for("missing_values", frame()["churned"], is_target=True) == ["drop_rows_with_nulls"]
    found = whatif.simulate(frame(), "churned", "missing_values", target="churned")
    assert [a["operation"] for a in found["alternatives"]] == ["drop_rows_with_nulls"]


def test_outliers_offer_capping_and_dropping():
    by_op = {a["operation"]: a for a in whatif.simulate(frame(), "spend", "outliers")["alternatives"]}
    assert by_op["cap_outliers"]["after"]["max"] < 300 and by_op["drop_outlier_rows"]["rows_dropped"] >= 1


def _state(choice: str, target: str | None = None) -> GraphState:
    return GraphState(
        session_id="s", file_path="f.csv", file_name="f.csv", file_size_bytes=1, chosen_fixes={"c1": choice},
        goal_context=GoalContext(use_case="ml_training", expected_output="x", target_column=target) if target else None,
    )


def _card(column: str = "spend") -> SuggestionCard:
    return SuggestionCard(
        card_id="c1", issue_id="i1", column_name=column, found="f", proposed_action="p", reasoning="r", tradeoff="t",
        operation="fill_median", operation_params={"column": column},
    )


class TestTheChosenFix:
    def test_an_allowed_alternative_replaces_the_cards_fix(self):
        card = _with_chosen_fix(_card(), "missing_values", _state("drop_rows_with_nulls"), frame())
        assert card.operation == "drop_rows_with_nulls" and card.operation_params == {"column": "spend"}

    def test_an_operation_the_finding_does_not_allow_is_ignored(self):
        assert _with_chosen_fix(_card(), "missing_values", _state("drop_column"), frame()).operation == "fill_median"
        assert _with_chosen_fix(_card(), "outliers", _state("fill_mean"), frame()).operation == "fill_median"

    def test_a_fill_on_the_target_is_ignored(self):
        card = _with_chosen_fix(_card("churned"), "missing_values", _state("fill_mode", target="churned"), frame())
        assert card.operation == "fill_median"  # unchanged: the payload cannot make the app fill the answers


def test_the_route():
    client = TestClient(app)
    buffer = io.StringIO()
    frame().to_csv(buffer, index=False)
    upload = client.post("/api/upload", files={"file": ("f.csv", io.BytesIO(buffer.getvalue().encode()), "text/csv")}).json()
    headers = {"X-Session-Token": upload["session_token"]}
    body = client.get(f"/api/whatif/{upload['session_id']}", params={"column": "spend", "issue_type": "missing_values"}, headers=headers).json()
    assert len(body["alternatives"]) == 4 and np.isfinite(body["before"]["mean"])
