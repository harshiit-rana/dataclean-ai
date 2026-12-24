"""Typo variants (#160): rare spellings merged into the much commoner one they are typos of, conservatively."""

from __future__ import annotations

import pandas as pd
import pytest

from app.services import cleaning_export, operations, profiling


def column(values: dict[str, int]) -> pd.Series:
    return pd.Series([v for v, n in values.items() for _ in range(n)])


class TestWhatCountsAsATypo:
    def test_a_rare_spelling_one_letter_from_a_common_one(self):
        assert operations.typo_variant_mapping(column({"California": 40, "Califronia": 2, "Texas": 30})) == {
            "Califronia": "California"
        }

    def test_two_letters_are_allowed_in_long_words_only(self):
        assert operations.typo_variant_mapping(column({"birmingham": 50, "birmxnghxm": 1})) == {"birmxnghxm": "birmingham"}
        assert operations.typo_variant_mapping(column({"premium": 50, "prxmixm": 1})) == {}
        assert operations.typo_variant_mapping(column({"Austria": 50, "Australia": 1})) == {}

    @pytest.mark.parametrize(
        "values",
        [
            {"cart": 50, "card": 1},  # short words a letter apart are often different words
            {"Austria": 50, "Australia": 1},  # two edits on a short word
            {"premium": 5, "premiun": 1},  # not ten times commoner
            {"premium": 50, "premiun": 4},  # the rare one is not rare enough
            {"Room 101": 50, "Room 102": 1},  # numbers differ: different things
        ],
    )
    def test_what_is_left_alone(self, values):
        assert operations.typo_variant_mapping(column(values)) == {}

    def test_a_rare_spelling_as_close_to_two_common_ones_is_left_alone(self):
        assert operations.typo_variant_mapping(column({"Mason": 50, "Masin": 1, "Masun": 0, "Marin": 50})) == {}

    def test_capitals_and_spaces_do_not_hide_a_typo(self):
        mapping = operations.typo_variant_mapping(column({"London": 40, " lodnon ": 1}))
        assert mapping == {" lodnon ": "London"}


class TestTheFindingAndTheFix:
    def frame(self):
        return pd.DataFrame({"state": ["California"] * 40 + ["Califronia"] * 2 + ["Texas"] * 30, "n": range(72)})

    def test_the_profiler_names_each_pair(self):
        issue = next(i for i in profiling.detect_issues(self.frame()) if "typo_pairs" in i.stats)
        assert issue.stats["typo_pairs"] == [{"value": "Califronia", "count": 2, "likely": "California", "likely_count": 40}]
        assert "'Califronia' for 'California'" in issue.description

    def test_the_operation_replaces_only_the_typos(self):
        out, before, after = operations.apply_operation(self.frame(), "merge_typo_variants", {"column": "state"})
        assert out["state"].value_counts().to_dict() == {"California": 42, "Texas": 30}
        assert before["unique_value_count"] == 3 and after["unique_value_count"] == 2

    def test_a_new_file_is_cleaned_with_the_sessions_table(self):
        learned = operations.learn(self.frame(), "merge_typo_variants", {"column": "state"})
        new = pd.DataFrame({"state": ["Califronia", "Texas", "Texsa"]})
        out, _, _ = operations.apply_operation(new, "merge_typo_variants", {"column": "state"}, learned=learned)
        # Only what the session learned: 'Texsa' was never in it, so it stays for validation to name.
        assert out["state"].tolist() == ["California", "Texas", "Texsa"]

    def test_the_cleaning_script_carries_the_table(self):
        learned = operations.learn(self.frame(), "merge_typo_variants", {"column": "state"})
        lines = cleaning_export._lines("merge_typo_variants", {"column": "state"}, learned, self.frame())
        assert lines == ["df['state'] = df['state'].replace({'Califronia': 'California'})"]


class TestListsAndRealWords:
    @pytest.mark.parametrize(
        "common,rare",
        [
            ("English,Spanish", "English,Danish"),  # one item two edits away
            ("English,Mandarin", "English,Sindarin"),
            ("Australia,USA", "Austria,USA"),
            ("Canada,USA", "Panama,USA"),
            ("Comedy,Sport", "Comedy,Short"),
        ],
    )
    def test_a_list_is_compared_item_by_item(self, common, rare):
        # The movies file in the real-error benchmark lost correct values to exactly these before (#160).
        assert operations.typo_variant_mapping(column({common: 50, rare: 1})) == {}

    def test_a_typo_inside_a_list_is_still_found(self):
        assert operations.typo_variant_mapping(column({"English,French": 50, "English,Frnech": 1})) == {
            "English,Frnech": "English,French"
        }
