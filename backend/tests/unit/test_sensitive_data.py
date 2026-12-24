"""Sensitive-data scanner and prompt masking (#159)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.graph_state import ColumnIssue
from app.services import profiling, sensitive_data
from app.services.prompts.explanation_prompts import build_explanation_messages
from app.services.prompts.profiling_prompts import build_profiling_agent_messages

SAMPLE = Path(__file__).resolve().parents[3] / "samples" / "subscription_churn.csv"


def kinds(frame: pd.DataFrame) -> dict[str, tuple[str, str]]:
    return {f.column: (f.kind, f.basis) for f in sensitive_data.scan(frame)}


class TestDetectors:
    def test_emails(self):
        found = kinds(pd.DataFrame({"contact": ["ana@example.com", "bob.smith@mail.co.uk", "x+y@site.org"]}))
        assert found == {"contact": ("email", "values")}

    def test_card_numbers_must_pass_the_luhn_check(self):
        good = ["4111 1111 1111 1111", "5500-0000-0000-0004", "340000000000009"]
        assert kinds(pd.DataFrame({"pay": good})) == {"pay": ("card", "values")}
        bad = ["4111 1111 1111 1112", "5500-0000-0000-0005", "340000000000001"]  # same shape, wrong check digit
        assert kinds(pd.DataFrame({"pay": bad})) == {}

    def test_ibans_must_pass_mod_97(self):
        assert kinds(pd.DataFrame({"acct": ["GB82 WEST 1234 5698 7654 32", "DE89370400440532013000"]})) == {"acct": ("iban", "values")}
        assert kinds(pd.DataFrame({"acct": ["GB82WEST12345698765433", "DE89370400440532013001"]})) == {}

    def test_phones_written_as_phones(self):
        found = kinds(pd.DataFrame({"tel_or_not": ["+44 20 7946 0958", "(555) 123-4567", "555.123.4567"]}))
        assert found["tel_or_not"] == ("phone", "values")

    @pytest.mark.parametrize(
        "values",
        [
            ["10234567", "10234568", "10234569"],  # customer ids
            ["2024-01-05", "2023-11-30", "2022-02-14"],  # dates
            ["10-07-2023", "11-08-2023", "01-01-2024"],  # dates with dashes
            ["1234567.89", "2345678.10", "999999.5"],  # amounts
        ],
    )
    def test_ids_dates_and_amounts_are_not_phones(self, values):
        assert kinds(pd.DataFrame({"value": values})) == {}

    def test_a_bare_digit_column_named_phone_is_flagged_by_its_name(self):
        assert kinds(pd.DataFrame({"mobile": ["5551234567", "5559876543"]})) == {"mobile": ("phone", "header")}

    def test_ip_and_ssn(self):
        assert kinds(pd.DataFrame({"addr": ["10.0.0.1", "192.168.1.254"]})) == {"addr": ("ip", "values")}
        assert kinds(pd.DataFrame({"id": ["123-45-6789", "234-56-7890"]})) == {"id": ("ssn", "values")}
        assert kinds(pd.DataFrame({"addr": ["999.1.1.1", "300.2.2.2"]})) == {}

    def test_names_and_addresses_by_their_header(self):
        found = kinds(pd.DataFrame({"first_name": ["Ana"], "LastName": ["Diaz"], "street": ["1 Main St"], "plan": ["basic"]}))
        assert found == {"first_name": ("name", "header"), "LastName": ("name", "header"), "street": ("address", "header")}

    def test_a_column_mostly_of_other_things_is_not_flagged(self):
        values = ["ana@example.com"] + ["basic"] * 9
        assert kinds(pd.DataFrame({"plan": values})) == {}

    def test_the_churn_sample(self):
        found = kinds(pd.read_csv(SAMPLE))
        assert found["email"] == ("email", "values")
        assert found["first_name"] == ("name", "header") and found["last_name"] == ("name", "header")
        assert "plan" not in found and "monthly_spend" not in found and "customer_id" not in found


class TestMasking:
    def test_mask_keeps_only_a_hint(self):
        assert sensitive_data.mask("ana@example.com", "email") == "a**@e******.com"
        assert sensitive_data.mask("4111 1111 1111 1111", "card") == "•••• 1111"
        assert sensitive_data.mask("Diaz", "name") == "D***"

    def test_an_issue_on_a_flagged_column_is_masked_in_both_prompts_and_kept_in_the_issue(self):
        frame = pd.DataFrame({"email": [" ana@example.com ", "bob@example.com", "cy@example.com"], "plan": [" basic ", "basic", "pro"]})
        issues = profiling.detect_issues(frame)
        sensitive_data.tag_issues(issues, sensitive_data.scan(frame))
        email_issue = next(i for i in issues if i.column_name == "email" and "spaces" in i.description)
        assert "ana@example.com" in email_issue.description  # the stored issue keeps the real value

        profiling_prompt = "".join(m.content for m in build_profiling_agent_messages(issues, None))
        explanation_prompt = "".join(m.content for m in build_explanation_messages(email_issue, None))
        for prompt in (profiling_prompt, explanation_prompt):
            assert "ana@example.com" not in prompt
            assert "a**@e******.com" in prompt
        # An issue on an ordinary column still quotes its values.
        assert "' basic '" in profiling_prompt

    def test_numbers_that_are_counts_are_never_masked(self):
        description, stats = sensitive_data.for_prompt(
            "3 values in 'email' have spaces (e.g. ' a@b.co ').", {"count": 3, "example": " a@b.co ", "sensitive_kind": "email"}
        )
        assert stats["count"] == 3 and "a@b.co" not in description and "a@b.co" not in str(stats)

    def test_without_a_tag_nothing_changes(self):
        issue = ColumnIssue(issue_id="i", column_name="plan", issue_type="inconsistent_format", severity="low", description="e.g. ' basic '", stats={"example": " basic "}, priority_score=0.1)
        assert sensitive_data.for_prompt(issue.description, issue.stats) == (issue.description, issue.stats)


def test_the_privacy_route_lists_columns_and_what_is_sent():
    client = TestClient(app)
    csv = b"email,plan\nana@example.com,basic\nbob@example.com,pro\n"
    upload = client.post("/api/upload", files={"file": ("p.csv", io.BytesIO(csv), "text/csv")}).json()
    body = client.get(f"/api/privacy/{upload['session_id']}", headers={"X-Session-Token": upload["session_token"]}).json()
    assert [c["column"] for c in body["sensitive_columns"]] == ["email"]
    assert body["sensitive_columns"][0]["example"] == "a**@e******.com"
    assert body["masking"] is True
    assert any("rows" in item for item in body["never_sent"])
