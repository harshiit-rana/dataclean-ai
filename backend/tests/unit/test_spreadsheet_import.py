"""Excel uploads (#163): turned into the CSV a CSV upload would have been, with the same limits, and hostile
workbooks refused before they are parsed."""

from __future__ import annotations

import datetime as dt
import io
import zipfile

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from app.main import app
from app.services import spreadsheet_import


def workbook(rows, *, sheets=None, formula_cell=None) -> bytes:
    book = Workbook()
    sheet = book.active
    sheet.title = "Data"
    for row in rows:
        sheet.append(row)
    if formula_cell:
        sheet[formula_cell] = "=A2*2"  # saved by openpyxl, so it has no cached value
    for name in sheets or []:
        book.create_sheet(name).append(["other"])
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def test_a_sheet_becomes_csv_with_numbers_dates_and_gaps_intact():
    raw = workbook([["id", "spend", "joined", "active"], [1, 12.5, dt.date(2024, 1, 5), True], [2, None, dt.datetime(2024, 2, 1, 9, 30), False]])
    converted = spreadsheet_import.to_csv(raw, max_rows=100, max_columns=10)
    assert converted.csv_bytes.decode() == "id,spend,joined,active\n1,12.5,2024-01-05,true\n2,,2024-02-01 09:30:00,false\n"
    assert (converted.rows, converted.columns, converted.sheet) == (2, 4, "Data")


def test_trailing_blank_rows_are_dropped_and_ragged_rows_padded():
    raw = workbook([["a", "b", "c"], [1], [None, None, None], [2, 3, 4]])
    assert spreadsheet_import.to_csv(raw, max_rows=100, max_columns=10).csv_bytes.decode() == "a,b,c\n1,,\n2,3,4\n"


def test_a_formula_with_no_saved_value_is_counted():
    raw = workbook([["a", "b"], [1, 2]], formula_cell="B2")
    assert spreadsheet_import.to_csv(raw, max_rows=100, max_columns=10).formulas_without_values == 1


def test_another_sheet_can_be_chosen_and_a_missing_one_is_named():
    raw = workbook([["a"], [1]], sheets=["Other"])
    assert spreadsheet_import.to_csv(raw, max_rows=10, max_columns=10, sheet="Other").sheet == "Other"
    with pytest.raises(spreadsheet_import.SpreadsheetError, match="Data, Other"):
        spreadsheet_import.to_csv(raw, max_rows=10, max_columns=10, sheet="Nope")


def test_rows_and_columns_over_the_limit_are_refused_while_reading():
    with pytest.raises(spreadsheet_import.SpreadsheetError, match="more than 5 rows"):
        spreadsheet_import.to_csv(workbook([["a"]] + [[i] for i in range(10)]), max_rows=5, max_columns=10)
    with pytest.raises(spreadsheet_import.SpreadsheetError, match="more than 3 columns"):
        spreadsheet_import.to_csv(workbook([list("abcdef")]), max_rows=5, max_columns=3)


def test_a_zip_bomb_is_refused_before_parsing():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
        archive.writestr("xl/worksheets/sheet1.xml", "0" * 50_000_000)  # 50 MB of zeros, a few KB packed
    with pytest.raises(spreadsheet_import.SpreadsheetError, match="expands"):
        spreadsheet_import.to_csv(out.getvalue(), max_rows=10, max_columns=10)


def test_macros_and_non_workbooks_are_refused():
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("xl/workbook.xml", "<workbook/>")
        archive.writestr("xl/vbaProject.bin", b"macro")
    with pytest.raises(spreadsheet_import.SpreadsheetError, match="macros"):
        spreadsheet_import.to_csv(out.getvalue(), max_rows=10, max_columns=10)
    with pytest.raises(spreadsheet_import.SpreadsheetError, match="valid .xlsx"):
        spreadsheet_import.to_csv(b"not a zip", max_rows=10, max_columns=10)


def test_uploading_a_workbook_starts_a_session_like_a_csv():
    client = TestClient(app)
    raw = workbook([["id", "plan"], [1, "basic"], [2, "pro"]])
    response = client.post("/api/upload", files={"file": ("customers.xlsx", io.BytesIO(raw), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["row_count"], body["columns"]) == (2, ["id", "plan"])
    assert body["converted_from"]["sheet"] == "Data"
    refused = client.post("/api/upload", files={"file": ("old.xls", io.BytesIO(b"x"), "application/vnd.ms-excel")})
    assert refused.status_code == 400 and ".xlsx" in refused.json()["detail"]


class TestJson:
    def test_an_array_of_records_flattened_one_level(self):
        raw = b'[{"id": 1, "address": {"city": "Leeds", "geo": {"lat": 53.8}}, "tags": ["a", "b"]}, {"id": 2, "address": {"city": "York"}}]'
        converted = spreadsheet_import.json_to_csv(raw, max_rows=10, max_columns=10)
        lines = converted.csv_bytes.decode().splitlines()
        assert {"id", "address.city", "tags"} <= set(lines[0].split(","))
        assert "Leeds" in lines[1] and '[""a"", ""b""]' in lines[1]  # a list kept as its JSON, not dropped
        assert converted.rows == 2

    def test_records_under_a_key_and_json_lines(self):
        assert spreadsheet_import.json_to_csv(b'{"meta": 1, "data": [{"a": 1}]}', max_rows=5, max_columns=5).rows == 1
        assert spreadsheet_import.json_to_csv(b'{"a": 1}\n{"a": 2}\n', max_rows=5, max_columns=5, lines=True).rows == 2

    @pytest.mark.parametrize("raw,message", [
        (b"not json", "valid JSON"), (b'{"a": 1}', "no list of records"), (b"[1, 2, 3]", "object with named fields"),
        (b"[]", "no records"),
    ])
    def test_what_is_not_tabular_is_refused_with_a_reason(self, raw, message):
        with pytest.raises(spreadsheet_import.SpreadsheetError, match=message):
            spreadsheet_import.json_to_csv(raw, max_rows=5, max_columns=5)

    def test_over_the_row_limit_is_refused(self):
        with pytest.raises(spreadsheet_import.SpreadsheetError, match="more than 2 records"):
            spreadsheet_import.json_to_csv(b'[{"a":1},{"a":2},{"a":3}]', max_rows=2, max_columns=5)

    def test_uploading_json_starts_a_session(self):
        client = TestClient(app)
        response = client.post("/api/upload", files={"file": ("r.json", io.BytesIO(b'[{"id":1,"plan":"basic"},{"id":2,"plan":"pro"}]'), "application/json")})
        assert response.status_code == 200, response.text
        assert response.json()["columns"] == ["id", "plan"] and response.json()["converted_from"]["format"] == "json"
