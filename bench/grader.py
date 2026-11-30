"""Sprawdzanie programu na testach: wspólne dla narzędzia `run_tests` (testy publiczne) i oceny końcowej
(testy publiczne + prywatne, jak w LiveCodeBench).

Porównanie wyjścia odtwarza lcb_runner/evaluation/testing_util.py (LiveCodeBench, commit 28fef95):
  stdin       linie po strip(); ta sama liczba linii; linia równa dosłownie albo jako lista liczb Decimal
  functional  wynik == oczekiwany (po json.loads), krotka traktowana jak lista
Limit 6 s na test i zatrzymanie na pierwszym błędzie też jak w LiveCodeBench. Różnica: program działa
w osobnym procesie z prawdziwym stdin (jak u sędziego), a nie w procesie oceny z podmienionym stdin.

    uv run python -m bench.grader configs/pilot.yaml <question_id> <plik.py>
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from bench.config import SandboxCfg, load_config
from bench.sandbox import execute
from bench.tasks import AgentTask, Task, TestCase, load_tasks

Verdict = Literal["pass", "wrong_answer", "runtime_error", "timeout", "memory_limit", "output_limit",
                  "setup_error", "no_code"]


@dataclass
class TestOutcome:
    __test__ = False

    index: int
    verdict: Verdict
    duration_s: float
    output: str = ""  # wyjście programu (stdin) albo repr wyniku (functional)
    stderr: str = ""
    message: str = ""


@dataclass
class GradeResult:
    passed: bool
    n_tests: int
    n_passed: int  # testy zaliczone przed pierwszym błędem
    first_failure: TestOutcome | None
    total_time_s: float
    outcomes: list[TestOutcome] = field(default_factory=list)

    def to_dict(self, with_outcomes: bool = False) -> dict:
        d = asdict(self)
        if not with_outcomes:
            d.pop("outcomes")
        return d


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.strip().split("\n")]


def _decimals(line: str) -> list[Decimal] | None:
    try:
        return [Decimal(x) for x in line.split()]
    except InvalidOperation:
        return None


def compare_stdout(output: str, expected: str) -> tuple[bool, str]:
    got, want = _lines(output), _lines(expected)
    if len(got) != len(want):
        return False, f"wrong number of output lines: got {len(got)}, expected {len(want)}"
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if g == w:
            continue
        dg, dw = _decimals(g), _decimals(w)
        if dg is None or dw is None or dg != dw:
            return False, f"line {i + 1} differs"
    return True, ""


def check_test(code: str, task: AgentTask, test: TestCase, index: int, cfg: SandboxCfg) -> TestOutcome:
    if task.test_type == "stdin":
        r = execute(code, cfg, stdin=test.input, timeout_s=cfg.test_timeout_s)
        output = r.stdout
    else:
        r = execute(code, cfg, timeout_s=cfg.test_timeout_s, func_name=task.func_name,
                    call_args=test.input, call_expected=test.output)
        output = r.call_result["repr"] if r.call_result else r.stdout
    if r.status != "ok":
        return TestOutcome(index, r.status, r.duration_s, output, r.stderr)
    if task.test_type == "stdin":
        ok, message = compare_stdout(output, test.output)
    else:
        ok, message = bool(r.call_result["ok"]), ""
    return TestOutcome(index, "pass" if ok else "wrong_answer", r.duration_s, output, r.stderr, message)


def run_tests(code: str, task: AgentTask, tests: tuple[TestCase, ...], cfg: SandboxCfg,
              stop_on_failure: bool = True) -> GradeResult:
    outcomes: list[TestOutcome] = []
    if not code or not code.strip():
        miss = TestOutcome(0, "no_code", 0.0, message="no program")
        return GradeResult(False, len(tests), 0, miss, 0.0, [miss])
    for i, test in enumerate(tests):
        o = check_test(code, task, test, i, cfg)
        outcomes.append(o)
        if o.verdict != "pass" and stop_on_failure:
            break
    first_fail = next((o for o in outcomes if o.verdict != "pass"), None)
    n_passed = sum(o.verdict == "pass" for o in outcomes) if first_fail is None else first_fail.index
    return GradeResult(first_fail is None, len(tests), n_passed, first_fail,
                       sum(o.duration_s for o in outcomes), outcomes)


def grade(code: str | None, task: Task, cfg: SandboxCfg) -> GradeResult:
    """Ocena końcowa przebiegu: wszystkie testy zadania (publiczne + prywatne)."""
    return run_tests(code or "", task, task.all_tests, cfg)


def main() -> None:
    p = argparse.ArgumentParser(description="Ocena programu na wszystkich testach zadania")
    p.add_argument("config")
    p.add_argument("question_id")
    p.add_argument("program")
    a = p.parse_args()
    cfg = load_config(a.config)
    (task,) = load_tasks(cfg, [a.question_id])
    res = grade(Path(a.program).read_text(), task, cfg.sandbox)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    sys.exit(0 if res.passed else 1)


if __name__ == "__main__":
    main()
