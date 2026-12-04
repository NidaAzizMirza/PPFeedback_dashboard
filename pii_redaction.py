"""
pii_redaction.py
----------------
Redact personal data from free-text survey comments before they are stored,
analysed or shown on a dashboard.

How it works (plain English)
    1. Regex rules find things with a fixed shape: emails, phone numbers,
       postcodes, card numbers, NI numbers, street addresses, long digit strings.
    2. An optional spaCy step finds people's names (the PERSON entity).
    3. Each match is replaced with a label such as [EMAIL] or [NAME].
    4. An audit is added per row (pii_count, pii_types) so you can check
       what was removed without keeping the original text.

Important limits
    - Regex + NER will miss some PII (odd spellings, names in lower case,
      addresses without a street word) and will over-redact a little.
      Test it on a hand-checked sample before relying on it.
    - Run this BEFORE anything is written to metrics.db, master.xlsx, GitHub
      or the dashboard. Do not store the raw comment next to the redacted one.

Usage in a pipeline
    from pii_redaction import redact_comments
    df = redact_comments(df, text_col="feedback", out_col="feedback_redacted",
                         drop_original=True)

Usage from the command line
    python pii_redaction.py raw.xlsx --col feedback --out redacted.xlsx

To add a rule:   extra_rules=[Rule("ORDER_ID", r"\\bORD-\\d{6}\\b")]
To skip a rule:  exclude_labels={"APP_REF"}
"""

from __future__ import annotations

import argparse
import re
import warnings
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Rule:
    """One redaction rule.

    label      -> placeholder text, shown as [LABEL]
    regex      -> pattern to find
    validator  -> optional check on the matched text; return False to keep it
                  (used to cut false positives, e.g. Luhn check for cards)
    A named group called "lead" is kept as-is (used for "my name is X").
    """
    label: str
    regex: str
    validator: Optional[Callable[[str], bool]] = None


def _luhn_ok(text: str) -> bool:
    """Card-number checksum. Stops random long numbers being tagged as cards."""
    digits = [int(c) for c in text if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _ip_ok(text: str) -> bool:
    """Each part of an IPv4 address must be 0-255 (rejects most version numbers)."""
    return all(int(p) <= 255 for p in text.split("."))


# Order matters: specific rules first, broad rules (NUMBER) last.
DEFAULT_RULES: tuple[Rule, ...] = (
    Rule("EMAIL", r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    Rule("URL", r"(?i:https?://|www\.)[^\s<>\"')\]]+"),
    Rule("NI_NUMBER", r"(?i:\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b)"),
    Rule("SORT_CODE", r"\b\d{2}-\d{2}-\d{2}\b"),
    Rule("CARD", r"(?<!\d)(?:\d[ \-]?){12,18}\d(?!\d)", _luhn_ok),
    Rule("IP_ADDRESS", r"\b(?:\d{1,3}\.){3}\d{1,3}\b", _ip_ok),
    # Planning Portal refs (PP-12345678) and LPA refs (23/01234/FUL).
    # These point to a property, so they are treated as personal data here.
    # Remove with exclude_labels={"APP_REF"} if the product team needs them.
    Rule("APP_REF", r"(?i:\b(?:PP-\d{6,9}|\d{2,4}/\d{3,6}/[A-Z0-9]{1,6})\b)"),
    # UK phone numbers: 07700 900123, 020 7946 0958, +44 (0)121 496 0000
    Rule("PHONE", r"(?<!\d)(?:\+44\s?\(?0?\)?\s?|\(?0)\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}(?!\d)"),
    # UK postcodes: B15 2TT, SW1A 1AA, EC1A1BB
    Rule("POSTCODE", r"(?i:\b[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}\b)"),
    # "14 Acacia Road", "22b High Street". Needs a capitalised name word
    # so "5 minutes walk" is left alone.
    Rule(
        "ADDRESS",
        r"\b\d{1,4}[A-Za-z]?,?\s+(?:[A-Z][a-z'\-]+\s+){1,3}"
        r"(?i:street|st|road|rd|avenue|ave|lane|ln|drive|dr|close|court|ct|"
        r"crescent|gardens|gdns|terrace|grove|square|mews)\b",
    ),
    # Self-introductions: "my name is Sarah Jones" -> "my name is [NAME]"
    Rule("NAME", r"(?P<lead>(?i:\bmy name is\s+))[A-Z][a-z'\-]+(?:\s+[A-Z][a-z'\-]+)?"),
    # Any other long digit run (account numbers, respondent IDs, phone numbers
    # typed without a leading 0).
    Rule("NUMBER", r"(?<![\w/])\d{8,}(?![\w/])"),
)

# Capitalised words spaCy sometimes tags as PERSON that you do not want removed.
# Lower case. Add your product / team names here.
DEFAULT_PERSON_ALLOWLIST: frozenset[str] = frozenset({
    "planning portal", "terraquest", "surveymonkey", "gov.uk",
})


def _make_repl(rule: Rule) -> Callable[[re.Match], str]:
    placeholder = f"[{rule.label}]"

    def repl(m: re.Match) -> str:
        if rule.validator and not rule.validator(m.group(0)):
            return m.group(0)
        return (m.groupdict().get("lead") or "") + placeholder

    return repl


# --------------------------------------------------------------------------- #
# Regex pass (vectorised)
# --------------------------------------------------------------------------- #
def redact_series(
    texts: pd.Series, rules: Iterable[Rule] = DEFAULT_RULES
) -> tuple[pd.Series, pd.DataFrame]:
    """Apply regex rules to a Series. Returns (redacted text, counts per label).

    Counts are worked out by counting placeholders before and after each rule,
    so no extra regex pass is needed.
    """
    s = texts.fillna("").astype(str)
    counts: dict[str, pd.Series] = {}

    for rule in rules:
        placeholder = re.escape(f"[{rule.label}]")
        before = s.str.count(placeholder)
        s = s.str.replace(re.compile(rule.regex), _make_repl(rule), regex=True)
        added = s.str.count(placeholder) - before
        counts[rule.label] = counts.get(rule.label, 0) + added

    return s, pd.DataFrame(counts, index=s.index)


# --------------------------------------------------------------------------- #
# Name pass (spaCy, optional)
# --------------------------------------------------------------------------- #
def load_ner(model: str = "en_core_web_sm"):
    """Load spaCy with only what NER needs. Returns None if unavailable."""
    try:
        import spacy

        return spacy.load(
            model, disable=["parser", "lemmatizer", "tagger", "attribute_ruler"]
        )
    except Exception as exc:  # missing package or model
        warnings.warn(
            f"spaCy model '{model}' not available ({exc}). Names will NOT be "
            f"redacted beyond 'my name is ...'. Fix: python -m spacy download {model}",
            stacklevel=2,
        )
        return None


def redact_persons(
    texts: pd.Series, nlp, allowlist: frozenset[str] = DEFAULT_PERSON_ALLOWLIST
) -> tuple[pd.Series, np.ndarray]:
    """Replace PERSON entities with [NAME]. Returns (text, count per row)."""
    values = texts.tolist()
    out = list(values)
    n_found = np.zeros(len(values), dtype=int)

    todo = [i for i, t in enumerate(values) if t.strip()]
    docs = nlp.pipe((values[i] for i in todo), batch_size=256)

    for i, doc in zip(todo, docs):
        spans = [
            e for e in doc.ents
            if e.label_ == "PERSON"
            and e.text.lower() not in allowlist
            and "[" not in e.text                      # already a placeholder
            and not any(c.isdigit() for c in e.text)
        ]
        if not spans:
            continue
        text = doc.text
        for e in reversed(spans):                      # right to left keeps offsets valid
            text = text[: e.start_char] + "[NAME]" + text[e.end_char:]
        out[i] = text
        n_found[i] = len(spans)

    return pd.Series(out, index=texts.index), n_found


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def redact_comments(
    df: pd.DataFrame,
    text_col: str = "feedback",
    out_col: str = "feedback_redacted",
    *,
    use_ner: bool = True,
    nlp=None,
    exclude_labels: Iterable[str] = (),
    extra_rules: Iterable[Rule] = (),
    person_allowlist: frozenset[str] = DEFAULT_PERSON_ALLOWLIST,
    drop_original: bool = False,
) -> pd.DataFrame:
    """Return a copy of df with a redacted comment column and an audit.

    Adds:  out_col     redacted text
           pii_count   number of items removed in that row
           pii_types   e.g. "EMAIL, NAME"
    Set drop_original=True so the raw comment is not carried forward.
    """
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found. Columns: {list(df.columns)}")

    exclude = set(exclude_labels)
    rules = [r for r in (*DEFAULT_RULES, *extra_rules) if r.label not in exclude]

    # Work on a clean 0..n-1 index so duplicate index values cannot cause trouble.
    raw = pd.Series(df[text_col].fillna("").astype(str).to_numpy())
    redacted, counts = redact_series(raw, rules)

    if use_ner and "NAME" not in exclude:
        nlp = nlp or load_ner()
        if nlp is not None:
            redacted, n_names = redact_persons(redacted, nlp, person_allowlist)
            counts["NAME"] = counts.get("NAME", 0) + n_names

    flags = pd.Series("", index=counts.index)
    for label in counts.columns:
        flags = flags + np.where(counts[label] > 0, label + ", ", "")

    out = df.copy()
    out[out_col] = redacted.to_numpy()
    out["pii_count"] = counts.sum(axis=1).to_numpy()
    out["pii_types"] = flags.str.rstrip(", ").to_numpy()
    if drop_original and text_col != out_col:
        out = out.drop(columns=[text_col])
    return out


def audit_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Rows affected per PII type. Safe to share: it holds no comment text."""
    exploded = (
        df["pii_types"].str.split(", ").explode().replace("", np.nan).dropna()
    )
    summary = exploded.value_counts().rename("rows_affected").to_frame()
    summary["pct_of_rows"] = (summary["rows_affected"] / len(df) * 100).round(1)
    return summary


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _read(path: str) -> pd.DataFrame:
    # dtype=str stops Excel-style conversion of long IDs to scientific notation.
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str)
    return pd.read_csv(path, dtype=str)


def _write(df: pd.DataFrame, path: str) -> None:
    if path.lower().endswith((".xlsx", ".xls")):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Redact PII from survey comments.")
    p.add_argument("input", help="CSV or XLSX file")
    p.add_argument("--col", default="feedback", help="comment column name")
    p.add_argument("--out", required=True, help="output CSV or XLSX file")
    p.add_argument("--no-ner", action="store_true", help="skip spaCy name detection")
    p.add_argument("--keep-original", action="store_true",
                   help="keep the raw comment column (default: drop it)")
    p.add_argument("--exclude", nargs="*", default=[], help="rule labels to skip")
    args = p.parse_args()

    df = redact_comments(
        _read(args.input),
        text_col=args.col,
        use_ner=not args.no_ner,
        exclude_labels=args.exclude,
        drop_original=not args.keep_original,
    )
    _write(df, args.out)

    print(f"Rows: {len(df)}  |  rows with PII: {(df['pii_count'] > 0).sum()}")
    print(audit_summary(df).to_string())


if __name__ == "__main__":
    main()