"""Columns that look personal or secret, found before anything is sent anywhere (#159).

Two kinds of evidence, kept apart in the result so the page can say which it is:
- **values:** most filled values match a checked pattern -- an email address, a phone number, a payment card number
  (Luhn-checked), an IBAN (mod-97 checked), an IP address, a US social security number;
- **header:** the column's name says it holds a name, an address, a date of birth or a government ID, which a value
  pattern cannot tell apart from ordinary text.

It never says a column is safe: a column it does not flag was only not matched by these checks.

Masking: issue descriptions and statistics quote a few real values (the commonest stray-space spelling, the largest
outlier). For an issue on a flagged column, `for_prompt` returns a copy with those values masked, which is what the
prompt builders send to the AI provider while the stored issue keeps the real values for the fixes and the page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd

# A column is flagged by its values when at least this share of a sample of its filled values match.
VALUE_SHARE = 0.8
SAMPLE = 2000

_EMAIL = re.compile(r"^[A-Za-z0-9._%+'-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PHONE = re.compile(r"^\+?[\d\s().-]{7,20}$")
_CARD = re.compile(r"^(?:\d[ -]?){12,18}\d$")
_IBAN = re.compile(r"^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$")
_IPV4 = re.compile(r"^(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)$")
_DATE_LIKE = re.compile(r"\d{4}[-./ ]\d{1,2}[-./ ]\d{1,2}|\d{1,2}[-./ ]\d{1,2}[-./ ]\d{2,4}")
_SSN = re.compile(r"^(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}$")

KINDS = {
    "email": "Email addresses",
    "phone": "Phone numbers",
    "card": "Payment card numbers",
    "iban": "Bank account numbers (IBAN)",
    "ip": "IP addresses",
    "ssn": "US social security numbers",
    "name": "Person names",
    "address": "Addresses",
    "birth_date": "Dates of birth",
    "government_id": "Government ID numbers",
}

# Header words, matched against the column name split into words (first_name -> {"first", "name"}).
_HEADER_KINDS: list[tuple[str, set[frozenset[str]]]] = [
    ("name", {frozenset({"first", "name"}), frozenset({"last", "name"}), frozenset({"full", "name"}),
              frozenset({"surname"}), frozenset({"firstname"}), frozenset({"lastname"}), frozenset({"fullname"}),
              frozenset({"given", "name"}), frozenset({"family", "name"}), frozenset({"customer", "name"}),
              frozenset({"contact", "name"}), frozenset({"patient", "name"}), frozenset({"employee", "name"})}),
    ("address", {frozenset({"address"}), frozenset({"street"}), frozenset({"postcode"}), frozenset({"zip"}),
                 frozenset({"zipcode"}), frozenset({"postal", "code"})}),
    ("phone", {frozenset({"phone"}), frozenset({"mobile"}), frozenset({"telephone"}), frozenset({"tel"}),
               frozenset({"cell"}), frozenset({"msisdn"})}),
    ("birth_date", {frozenset({"dob"}), frozenset({"birth"}), frozenset({"birthday"}), frozenset({"birthdate"})}),
    ("government_id", {frozenset({"ssn"}), frozenset({"passport"}), frozenset({"national", "id"}),
                       frozenset({"tax", "id"}), frozenset({"nino"}), frozenset({"aadhaar"}), frozenset({"pan"})}),
]


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _iban_ok(value: str) -> bool:
    moved = value[4:] + value[:4]
    number = "".join(str(int(ch, 36)) for ch in moved)
    return int(number) % 97 == 1


def _is_card(value: str) -> bool:
    if not _CARD.match(value):
        return False
    digits = re.sub(r"\D", "", value)
    return 13 <= len(digits) <= 19 and _luhn(digits)


def _is_phone(value: str) -> bool:
    """A phone number written as one: a leading + or separators between digit groups, 7 to 15 digits (E.164's
    limit). A bare run of digits is not enough on its own: customer ids and amounts look the same. Those count only
    when the column's name says phone (`_HEADER_KINDS`)."""
    if not _PHONE.match(value):
        return False
    digits = re.sub(r"\D", "", value)
    if not 7 <= len(digits) <= 15:
        return False
    if re.fullmatch(r"\d+\.\d+", value) or _DATE_LIKE.fullmatch(value.strip()):
        return False  # a decimal number, or a date such as 2024-01-05 or 10-07-2023
    return value.startswith("+") or bool(re.search(r"\d[\s().-]+\d", value))


_VALUE_CHECKS = [
    ("email", lambda v: bool(_EMAIL.match(v))),
    ("card", _is_card),
    ("iban", lambda v: bool(_IBAN.match(v.replace(" ", "").upper())) and _iban_ok(v.replace(" ", "").upper())),
    ("ssn", lambda v: bool(_SSN.match(v))),
    ("ip", lambda v: bool(_IPV4.match(v))),
    ("phone", _is_phone),
]


def _words(column: str) -> set[str]:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(column))
    return {w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w}


@dataclass(frozen=True)
class Finding:
    column: str
    kind: str
    basis: str  # "values" | "header"
    share: float | None  # share of the sampled values that matched, for basis "values"
    example: str | None  # one masked example

    def as_dict(self) -> dict:
        return {
            "column": self.column,
            "kind": self.kind,
            "label": KINDS[self.kind],
            "basis": self.basis,
            "share": None if self.share is None else round(self.share, 3),
            "example": self.example,
        }


def mask(value: object, kind: str | None = None) -> str:
    """A value with all but a hint hidden: `ana@example.com` -> `a**@e******.com`, `4111 1111 1111 1111` -> `•••• 1111`."""
    text = str(value)
    if kind == "email" and "@" in text:
        local, _, domain = text.partition("@")
        host, dot, tld = domain.rpartition(".")
        return f"{local[:1]}{'*' * max(len(local) - 1, 1)}@{host[:1]}{'*' * max(len(host) - 1, 1)}{dot}{tld}"
    digits = re.sub(r"\D", "", text)
    if kind in {"card", "iban", "phone", "ssn", "government_id"} and len(digits) >= 4:
        return f"•••• {digits[-2:]}" if kind == "phone" else f"•••• {digits[-4:]}"
    stripped = text.strip()
    if len(stripped) <= 1:
        return "*"
    return stripped[0] + "*" * (len(stripped) - 1)


def scan(df: pd.DataFrame) -> list[Finding]:
    """Every column that looks sensitive, by its values first and its name second."""
    findings: list[Finding] = []
    for column in df.columns:
        series = df[column].dropna()
        name = str(column)
        found: Finding | None = None
        if not series.empty:
            values = series.astype(str).str.strip()
            values = values[values != ""]
            if len(values) > SAMPLE:
                values = values.sample(SAMPLE, random_state=0)
            if not values.empty:
                for kind, check in _VALUE_CHECKS:
                    hits = values.map(check)
                    share = float(hits.mean())
                    if share >= VALUE_SHARE:
                        found = Finding(name, kind, "values", share, mask(values[hits].iloc[0], kind))
                        break
        if found is None:
            words = _words(name)
            for kind, patterns in _HEADER_KINDS:
                if any(pattern <= words for pattern in patterns):
                    example = mask(series.iloc[0], kind) if not series.empty else None
                    found = Finding(name, kind, "header", None, example)
                    break
        if found is not None:
            findings.append(found)
    return findings


# Statistics keys whose numbers are values from the file (the largest outlier, say) rather than counts or shares.
_VALUE_KEY_HINTS = ("value", "example", "largest", "smallest", "min", "max", "top", "sample")
_COUNT_KEY_HINTS = ("count", "distinct", "padded", "rate", "share", "rows", "found", "fence", "score")


def _is_value_key(key: str) -> bool:
    k = key.lower()
    return any(h in k for h in _VALUE_KEY_HINTS) and not any(h in k for h in _COUNT_KEY_HINTS)


def _quoted(stats: dict) -> set[str]:
    """The values from the file that these statistics quote, trimmed: text anywhere, numbers only under value keys."""
    found: set[str] = set()

    def walk(obj, value_key: bool) -> None:
        if isinstance(obj, str):
            if obj.strip():
                found.add(obj.strip())
        elif isinstance(obj, bool):
            return
        elif isinstance(obj, (int, float)):
            if value_key:
                found.update({str(obj), f"{obj:,.2f}", f"{obj:.2f}"})
        elif isinstance(obj, list):
            for item in obj:
                walk(item, value_key)
        elif isinstance(obj, dict):
            for key, item in obj.items():
                walk(item, value_key or _is_value_key(str(key)))

    for key, value in stats.items():
        if key != "sensitive_kind":
            walk(value, _is_value_key(key))
    return found


def _replace(text: str, raw: set[str], kind: str) -> str:
    for value in sorted(raw, key=len, reverse=True):
        if value and value in text:
            text = text.replace(value, mask(value, kind))
    return text


def _mask_stats(obj, raw: set[str], kind: str, value_key: bool = False):
    if isinstance(obj, str):
        return _replace(obj, raw, kind)
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return mask(obj, kind) if value_key else obj
    if isinstance(obj, list):
        return [_mask_stats(item, raw, kind, value_key) for item in obj]
    if isinstance(obj, dict):
        return {k: _mask_stats(v, raw, kind, value_key or _is_value_key(str(k))) for k, v in obj.items()}
    return obj


def for_prompt(description: str, stats: dict) -> tuple[str, dict]:
    """The description and statistics to send to the AI provider: masked when the issue's column was flagged
    (`stats["sensitive_kind"]`), unchanged otherwise. Counts and shares are left as they are."""
    kind = stats.get("sensitive_kind") if isinstance(stats, dict) else None
    if not kind:
        return description, stats
    raw = _quoted(stats)
    masked = {k: (v if k == "sensitive_kind" else _mask_stats(v, raw, kind, _is_value_key(k))) for k, v in stats.items()}
    return _replace(description, raw, kind), masked


def tag_issues(issues: list, findings: list[Finding]) -> None:
    """Marks each issue on a flagged column with the kind of data it holds, so prompts mask its quoted values."""
    kinds = {f.column: f.kind for f in findings}
    for issue in issues:
        kind = kinds.get(str(getattr(issue, "column_name", "")))
        if kind:
            issue.stats = {**issue.stats, "sensitive_kind": kind}
