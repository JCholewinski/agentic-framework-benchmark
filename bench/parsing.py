"""Odczyt odpowiedzi agentów: program z odpowiedzi Wykonawcy i werdykt Weryfikatora.

Te same funkcje we wszystkich konfiguracjach, więc metryki formatu liczymy jednakowo.

Werdykt (schemat z bench/prompts.py):  {"verdict": "pass" | "fail", "feedback": "..."}
  format "ok"        cała odpowiedź to poprawny JSON zgodny ze schematem
  format "repaired"  werdykt dało się odczytać, ale z odstępstwem (blok ```json, tekst wokół, wielkie litery,
                     brak lub zły typ `feedback`): liczymy jako błąd formatu JSON, przebieg idzie dalej
  format "invalid"   nie ma werdyktu: liczymy jako błąd formatu; orkiestracja traktuje to jak `fail`
`has_code`: w `feedback` jest kod (blok ``` albo linie def/class/import), czyli Weryfikator próbował poprawiać
program wbrew swojej roli (metryka; nic nie wycinamy).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Literal

VerdictFormat = Literal["ok", "repaired", "invalid"]

_FENCE = re.compile(r"^\s*```")
_CODE_LINE = re.compile(r"^\s*(def |class |import |from \S+ import )", re.MULTILINE)


def extract_code(text: str | None) -> str | None:
    """Program z ostatniego bloku ``` w odpowiedzi (None, gdy bloku nie ma)."""
    if not text:
        return None
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if _FENCE.match(line)]
    if len(fences) < 2:
        return None
    code = "\n".join(lines[fences[-2] + 1 : fences[-1]])
    return code if code.strip() else None


@dataclass
class Verdict:
    verdict: Literal["pass", "fail"] | None
    feedback: str
    format: VerdictFormat
    has_code: bool
    raw: str

    @property
    def passed(self) -> bool:
        return self.verdict == "pass"

    def to_dict(self) -> dict:
        return asdict(self)


def _json_objects(text: str):
    """Wszystkie obiekty JSON w tekście, od lewej (np. JSON w bloku ``` albo po zdaniu wstępu)."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            yield obj
        i = text.find("{", end)


def contains_code(feedback: str) -> bool:
    return "```" in feedback or bool(_CODE_LINE.search(feedback))


def parse_verdict(text: str | None) -> Verdict:
    raw = text or ""
    strict = None
    try:
        strict = json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    if isinstance(strict, dict) and strict.get("verdict") in ("pass", "fail") and isinstance(
            strict.get("feedback"), str):
        fb = strict["feedback"]
        return Verdict(strict["verdict"], fb, "ok", contains_code(fb), raw)

    candidates = [strict] if isinstance(strict, dict) else []
    candidates += list(_json_objects(raw))
    for obj in candidates:
        v = obj.get("verdict")
        if isinstance(v, str) and v.strip().lower() in ("pass", "fail"):
            fb = obj.get("feedback")
            fb = fb if isinstance(fb, str) else ("" if fb is None else json.dumps(fb, ensure_ascii=False))
            return Verdict(v.strip().lower(), fb, "repaired", contains_code(fb), raw)

    return Verdict(None, "", "invalid", contains_code(raw), raw)
