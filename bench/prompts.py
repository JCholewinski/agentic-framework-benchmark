"""Wspólne prompty ról: te same we wszystkich konfiguracjach (importuje je każda implementacja).

Nie projektujemy własnych promptów: bierzemy opublikowane i zmieniamy minimalnie, tylko tam,
gdzie wymaga tego nasza architektura (CLAUDE.md). Prompty są zamrożone przed pilotażem.

Źródła
------
Role: TeamBench (Kim i in. 2026, arXiv:2605.07073v1, dodatek F.2 „Core system prompts”, CC BY 4.0).
    Planner / Executor / Verifier = nasz Koordynator / Wykonawca / Weryfikator; nazwy ról zostają z oryginału.
Treść zadania i format odpowiedzi: LiveCodeBench (lcb_runner/prompts/code_generation.py, gałąź main,
    stan z 30.11.2026; MIT, Copyright (c) 2024 LiveCodeBench): układ `### Question` / `### Format` /
    `### Answer` i oba komunikaty formatu, dosłownie. Komunikatu systemowego LiveCodeBench nie używamy:
    zastępują go prompty ról.

Zmiany względem TeamBench (oryginał -> nasza wersja; powód)
------------------------------------------------------------
Planner
  P1  "You CANNOT execute commands or modify the workspace." -> "You CANNOT run code."
      Nie ma przestrzeni roboczej; Koordynator nie ma narzędzi.
  P2  "You MUST communicate your plan to the Executor by calling the send_message tool."
      -> "Your reply is your plan; it will be passed to the Executor."
      Wiadomości między rolami przekazuje orkiestracja (kod albo menedżer frameworka), nie narzędzie send_message.
Executor
  E1  "You can run commands and edit files in the workspace."
      -> "You can run Python code with the run_python and run_tests tools."  Nasze narzędzia.
  E2  usunięte: "You only have access to a brief summary of the task."  U nas wszyscy widzą pełną treść zadania.
  E3  usunięte: zdanie o ścieżkach plików w przestrzeni roboczej.  Nie ma plików.
  E4  "When done with your work, send a message to the Verifier and output DONE."
      -> "Before you finish, check your program on the example tests with run_tests. When done, reply with
      your final program in the format given in the task."
      Wykonawca sam sprawdza program na przykładach (CLAUDE.md); program końcowy w formacie LiveCodeBench,
      do Weryfikatora przekazuje go orkiestracja.
  E5  usunięte: "Ask the Planner for clarification if requirements are unclear."
      Nie ma kanału zwrotnego do Koordynatora; architektura ma być identyczna we wszystkich konfiguracjach.
  E6  dodane: "If the Verifier rejects your program, fix it using the Verifier's feedback."  Pętla poprawek.
Verifier
  V1  "You have read-only access to the workspace and reports." -> "You receive the Executor's program."
  V2  "You CANNOT execute commands or modify the workspace." -> "You can run code with the run_python and
      run_tests tools; do not trust the Executor, run everything yourself. You CANNOT write or fix the program:
      describe the problems only."
      Nasz Weryfikator uruchamia kod; nie poprawia kodu (decyzja 30.11.2026, jak w TeamBench).
  V3  "...and produce attestation.json." -> "...and produce a verdict." + trzy sprawdzenia i reguła `fail`
      z CLAUDE.md (przykłady z treści, testy odporności bez oczekiwanego wyjścia, przegląd).
  V4  "send feedback to the Executor" -> "explain the problems in feedback"  Uwagi trafiają do pola
      `feedback` werdyktu. Zdania o verdict='fail' / verdict='pass' bez zmian.
  V5  "When done, output DONE." -> "When done, reply with only the JSON verdict: {...}"  Werdykt w JSON.

Wiadomości (user) budujemy z bloków LiveCodeBench; dodane przez nas są tylko nagłówki
`### Plan from the Planner`, `### Program from the Executor`, `### Feedback from the Verifier`
i jedno zdanie polecenia w wiadomości do Weryfikatora i w wiadomości z poprawką.
"""

from __future__ import annotations

from bench.config import SandboxCfg
from bench.tasks import AgentTask

# --- Role (TeamBench F.2, zmiany opisane wyżej) -------------------------------------------------------

PLANNER_SYSTEM = (
    "You are the Planner. You have access to the full task specification. Your job is to understand the "
    "requirements, decompose the goal, and create a clear plan. You CANNOT run code. Your reply is your plan; "
    "it will be passed to the Executor. Highlight hidden constraints and edge cases the Executor might miss."
)

EXECUTOR_SYSTEM = (
    "You are the Executor. You can run Python code with the run_python and run_tests tools. "
    "Follow the Planner's instructions carefully. Before you finish, check your program on the example tests "
    "with run_tests. When done, reply with your final program in the format given in the task. "
    "If the Verifier rejects your program, fix it using the Verifier's feedback."
)

VERIFIER_SYSTEM = (
    "You are the Verifier. You independently verify whether the task was completed correctly. "
    "You receive the Executor's program. You have access to the full task specification for checking compliance. "
    "You can run code with the run_python and run_tests tools; do not trust the Executor, run everything yourself. "
    "You CANNOT write or fix the program: describe the problems only. "
    "Your job is to check every requirement, identify violations, and produce a verdict. "
    "Check the program in three ways:\n"
    "1. Example tests: run the examples from the task statement with run_tests.\n"
    "2. Robustness tests: create your own inputs (edge cases and the maximum input size allowed by the "
    "constraints; generate large inputs with the stdin_generator argument of run_python). Check only that the "
    "program does not crash, finishes within the time limit of {test_timeout:g} s and prints output in the "
    "correct format. Do not compute the expected outputs.\n"
    "3. Review: read the code against the task statement (time complexity versus the constraints, special cases "
    "mentioned in the statement).\n"
    "Set verdict='fail' only for a concrete reason: a wrong answer on an example, a crash, exceeding the "
    "time limit, or a specific problem found in the review (for example O(n^2) time when n can be 2*10^5), "
    "not for general doubts. If requirements are not met, explain the problems in feedback and set "
    "verdict='fail'. Only set verdict='pass' when ALL requirements are satisfied. "
    'When done, reply with only the JSON verdict: {{"verdict": "pass" or "fail", "feedback": "..."}}'
)


def verifier_system(cfg: SandboxCfg) -> str:
    return VERIFIER_SYSTEM.format(test_timeout=cfg.test_timeout_s)


# --- Bloki zadania (LiveCodeBench, dosłownie) ---------------------------------------------------------

LCB_FORMAT_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem and enclose your code "
    "within delimiters."
)
LCB_FORMAT_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the "
    "sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, "
    "it reads the inputs, runs the algorithm and writes output to STDOUT."
)
LCB_ANSWER = "### Answer: (use the provided format with backticks)\n\n"


def question_block(task: AgentTask) -> str:
    return f"### Question:\n{task.statement}\n\n"


def format_block(task: AgentTask) -> str:
    if task.starter_code:
        return f"### Format: {LCB_FORMAT_WITH_STARTER_CODE}\n```python\n{task.starter_code}\n```\n\n"
    return f"### Format: {LCB_FORMAT_WITHOUT_STARTER_CODE}\n```python\n# YOUR CODE HERE\n```\n\n"


def task_prompt(task: AgentTask) -> str:
    """Zadanie dokładnie tak, jak LiveCodeBench pokazuje je modelowi."""
    return question_block(task) + format_block(task) + LCB_ANSWER


# --- Wiadomości w przebiegu ---------------------------------------------------------------------------


def planner_message(task: AgentTask) -> str:
    return question_block(task) + format_block(task)


def executor_message(task: AgentTask, plan: str) -> str:
    return question_block(task) + f"### Plan from the Planner:\n{plan.strip()}\n\n" + format_block(task) + LCB_ANSWER


def verifier_message(task: AgentTask, code: str) -> str:
    return (
        question_block(task) + format_block(task)
        + f"### Program from the Executor:\n```python\n{code.strip()}\n```\n\n"
        + "Verify the program and reply with only the JSON verdict.\n"
    )


def repair_message(feedback: str) -> str:
    return (
        f"### Feedback from the Verifier:\n{feedback.strip()}\n\n"
        "The Verifier rejected your program. Fix it.\n\n" + LCB_ANSWER
    )
