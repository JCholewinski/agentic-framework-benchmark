"""Kontrola oceny (krok 3) na zadaniach pilotażowych, na prawdziwych ukrytych testach.

    uv run python scripts/check_grader.py configs/pilot.yaml

Dla każdego zadania z cfg.tasks.file:
  - rozwiązanie wzorcowe z data/reference/<id>.py (napisane ręcznie) ma dostać `pass`;
  - kontrole negatywne: zła odpowiedź, błąd składni, brak kodu mają dostać odpowiedni werdykt;
  - data/reference/<id>_bruteforce.py (jeśli jest): poprawny, ale za wolny, ma dostać `timeout`
    (albo `memory_limit`) dopiero po zaliczeniu części testów.
Kończy się kodem 1, jeśli którykolwiek werdykt jest inny niż oczekiwany.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bench.config import load_config
from bench.grader import grade
from bench.tasks import Task, load_tasks

REF_DIR = Path("data/reference")


def controls(task: Task) -> list[tuple[str, str, set[str]]]:
    """(nazwa, kod, dopuszczalne werdykty)."""
    out = []
    ref = REF_DIR / f"{task.question_id}.py"
    if ref.exists():
        out.append(("wzorcowe", ref.read_text(), {"pass"}))
    slow = REF_DIR / f"{task.question_id}_bruteforce.py"
    if slow.exists():
        out.append(("brute force", slow.read_text(), {"timeout", "memory_limit"}))
    if task.test_type == "stdin":
        wrong = "print(-1)"
    else:
        wrong = f"class Solution:\n    def {task.func_name}(self, *args):\n        return None\n"
    out += [
        ("zła odpowiedź", wrong, {"wrong_answer"}),
        ("błąd składni", "def f(:\n", {"runtime_error"}),
        ("brak kodu", "", {"no_code"}),
    ]
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    a = p.parse_args()
    cfg = load_config(a.config)
    failures = 0
    print(f"{'zadanie':<12} {'poziom':<7} {'program':<14} {'werdykt':<14} {'zaliczone':>10} {'czas':>7}  ok?")
    for task in load_tasks(cfg):
        for name, code, expected in controls(task):
            r = grade(code, task, cfg.sandbox)
            verdict = "pass" if r.passed else r.first_failure.verdict
            ok = verdict in expected
            if name == "brute force":
                ok = ok and r.n_passed > 0  # małe testy ma zaliczyć
            failures += not ok
            print(f"{task.question_id:<12} {task.difficulty:<7} {name:<14} {verdict:<14} "
                  f"{r.n_passed:>4}/{r.n_tests:<5} {r.total_time_s:>6.1f}s  {'OK' if ok else '!! oczekiwano ' + '/'.join(expected)}")
    print("\nWszystko zgodne z oczekiwaniami." if not failures else f"\n!! Niezgodności: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
