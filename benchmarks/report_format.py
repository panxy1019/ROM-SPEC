"""Predeclared secondary parser for GSM8K formatting sensitivity."""

import json
import re
from fractions import Fraction
from pathlib import Path

from benchmarks.paired_rom import ROOT, file_digest


RULES = {
    "version": "gsm8k-secondary-format-v1",
    "population": "Exactly the completed, checksum-sealed GSM8K responses the primary rubric cannot parse.",
    "precedence": [
        "Try the payload of the last explicit LaTeX boxed command. Accept exactly a signed integer, decimal or simple fraction.",
        "Otherwise inspect the final nonblank line. Accept a bare signed integer, decimal or simple fraction.",
        "A final line labelled Answer, Final answer, or The answer is may append plain alphabetic units after its one numeral.",
        "Accept valid thousands groups, leading dollar currency, and outer Markdown or inline-math wrappers.",
        "Abstain on any other form, including multiple numeral expressions, arbitrary narrative, and missing answers.",
    ],
    "outcomes": {
        "recovery": "Extracted numeral exactly equals the reference.",
        "wrong": "An extracted numeral differs from the reference.",
        "abstention": "No unambiguous numeral was extracted.",
    },
}

_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_NUMBER = rf"[+-]?(?:(?:{_INTEGER})(?:\.[0-9]+)?|\.[0-9]+)(?:[ \t]*/[ \t]*[0-9]+)?"
_PLAIN = re.compile(rf"\$?[ \t]*({_NUMBER})[ \t]*\.?")
_WITH_UNITS = re.compile(rf"\$?[ \t]*({_NUMBER})(?:[ \t]+[A-Za-z]+(?:[- \t]+[A-Za-z]+)*)?[ \t]*\.?")
_BOX = re.compile(r"\\boxed[ \t\r\n]*\{")
_LABEL = re.compile(
    r"^(?:#{1,6}[ \t]*)?(?:the[ \t]+)?(?:final[ \t]+)?answer"
    r"(?:[ \t]+is\b[ \t]*:?|[ \t]*:)[ \t]*(.*)$",
    re.IGNORECASE,
)
_EMPHASIS = "*_ \x60"


def outer_markup(text):
    value = text.strip()
    for left, right in (("**", "**"), ("__", "__"), ("\x60", "\x60"), ("\\(", "\\)"), ("$", "$")):
        if value.startswith(left) and value.endswith(right) and len(value) > len(left) + len(right):
            value = value[len(left):-len(right)].strip()
    return value


def parse_number(text, units=False):
    text = outer_markup(text)
    if len(text) > 160:
        return None
    match = (_WITH_UNITS if units else _PLAIN).fullmatch(text)
    if match is None:
        return None
    value = match.group(1).replace(",", "").replace(" ", "").replace("\t", "")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def secondary_answer(text):
    sites = list(_BOX.finditer(text))
    if sites:
        start = sites[-1].end()
        end = text.find("}", start)
        boxed = parse_number(text[start:end]) if end != -1 else None
        if boxed is not None:
            return "boxed", boxed
    last = next((line.strip() for line in reversed(text.splitlines()) if line.strip()), "")
    labeled = _LABEL.fullmatch(outer_markup(last).strip(_EMPHASIS))
    if labeled:
        numeral = parse_number(labeled[1].strip(_EMPHASIS), units=True)
        if numeral is not None:
            return "final_label", numeral
    bare = parse_number(last)
    return ("final_bare", bare) if bare is not None else (None, None)


def provenance():
    source = Path(__file__).resolve()
    definition = {"rules": RULES, "source": str(source), "source_sha256": file_digest(source)}
    path = ROOT / "runtime" / "predeclared" / "format-sensitivity.json"
    if path.exists():
        pinned = json.loads(path.read_text(encoding="utf-8"))
        if any(pinned.get(key) != value for key, value in definition.items()):
            raise ValueError("Secondary parser differs from its predeclared rules or source")
        definition = {"declaration": str(path), **pinned}
    return definition
