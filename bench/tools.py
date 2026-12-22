"""Narzędzia agentów: `run_python` i `run_tests`. Te same we wszystkich frameworkach.

`make_tools(task, cfg, log, agent, budget)` zwraca zwykłe funkcje Pythona (z adnotacjami typów i docstringiem),
które każdy framework opakowuje po swojemu. Nazwy, opisy i schemat argumentów są tu w jednym miejscu
(`TOOL_SPECS`), więc model widzi wszędzie to samo. Każde wywołanie trafia do `ToolLog` (metryki przebiegu).

Narzędzia nie widzą ukrytych testów: dostają `AgentTask`, w którym ich nie ma.

Limit wywołań na turę (`ToolBudget`, `limits.max_tool_calls_per_turn`): ponad limit narzędzie nie uruchamia
kodu, tylko odpowiada komunikatem z prośbą o odpowiedź (wpis `call_limit`). Licznik agenta zeruje się na
końcu jego tury (RunContext: zgłoszenie programu / program Wykonawcy, werdykt Weryfikatora), więc działa
jednakowo we wszystkich frameworkach, bez ich ustawień.
"""

from __future__ import annotations

import inspect
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from bench.config import SandboxCfg
from bench.grader import run_tests as _run_tests
from bench.sandbox import ExecResult, execute, truncate
from bench.tasks import AgentTask

RUN_PYTHON_DESC = (
    "Run a Python 3.12 program and return its exit status, running time, stdout and stderr. "
    "The program reads standard input from `stdin`. For large inputs, pass `stdin_generator` instead: "
    "a Python program whose standard output becomes the standard input of `code` (the generated input "
    "itself is not returned, only its size). Each program has a time limit of {exec_timeout:g} s and a "
    "memory limit of {memory} MB. Long outputs are shortened."
)
RUN_TESTS_DESC = (
    "Run a solution on the example tests from the problem statement and report, for each test, "
    "pass or the kind of failure, with the input, expected output and actual output. "
    "{kind} Time limit per test: {test_timeout:g} s."
)
# Argumenty, których nie da się odczytać jako JSON, trafiają do narzędzia jako jedyny argument `raw`
# (tak robi MAF; LangGraph przekazuje tak `invalid_tool_calls`), więc obie konfiguracje dają ten sam komunikat.
RAW_ARGUMENTS = "raw"
KIND_STDIN = "The solution is a complete program that reads standard input and writes standard output."
KIND_FUNCTIONAL = "The solution must define `class Solution` with the method `{func_name}` from the starter code."


def tool_specs(task: AgentTask, cfg: SandboxCfg) -> dict[str, dict]:
    """Nazwa -> {description, parameters (JSON Schema)}; jedno źródło opisów narzędzi."""
    kind = KIND_STDIN if task.test_type == "stdin" else KIND_FUNCTIONAL.format(func_name=task.func_name)
    return {
        "run_python": {
            "description": RUN_PYTHON_DESC.format(exec_timeout=cfg.exec_timeout_s, memory=cfg.memory_limit_mb),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Complete Python program to run."},
                    "stdin": {"type": "string", "description": "Standard input for the program (optional)."},
                    "stdin_generator": {
                        "type": "string",
                        "description": "Python program that prints the standard input for `code` (optional).",
                    },
                },
                "required": ["code"],
            },
        },
        "run_tests": {
            "description": RUN_TESTS_DESC.format(kind=kind, test_timeout=cfg.test_timeout_s),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Complete solution code."}},
                "required": ["code"],
            },
        },
    }


@dataclass
class ToolCallRecord:
    agent: str
    tool: str
    started_at: float  # time.time()
    duration_s: float
    status: str  # ok | bad_arguments | tool_exception | call_limit
    code_chars: int
    detail: dict = field(default_factory=dict)


class ToolBudget:
    """Liczba wywołań narzędzi przez każdego agenta w bieżącej turze (wątkobezpieczne)."""

    def __init__(self, per_turn: int) -> None:
        self.per_turn = per_turn
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}

    def take(self, agent: str) -> bool:
        """Zlicza wywołanie; False, gdy przekracza limit tury."""
        with self._lock:
            self._used[agent] = self._used.get(agent, 0) + 1
            return self._used[agent] <= self.per_turn

    def reset(self, agent: str) -> None:
        with self._lock:
            self._used[agent] = 0


CALL_LIMIT_MSG = ("Error: tool call limit reached ({limit} calls in this turn); the tool was not run. "
                  "Do not call tools again in this turn: give your answer now.")


class ToolLog:
    """Wywołania narzędzi w jednym przebiegu (wątkobezpieczne: frameworki mogą wołać równolegle)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.records: list[ToolCallRecord] = []

    def add(self, rec: ToolCallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    def to_list(self) -> list[dict]:
        with self._lock:
            return [asdict(r) for r in self.records]


def _describe(r: ExecResult, cfg: SandboxCfg, timeout_s: float) -> str:
    status = r.status
    if status == "timeout":
        status = f"timeout (killed after {timeout_s:g} s)"
    elif status == "memory_limit":
        status = f"memory_limit (over {cfg.memory_limit_mb} MB)"
    elif status == "output_limit":
        status = f"output_limit (over {cfg.max_file_mb} MB written)"
    parts = [f"status: {status}", f"exit code: {r.exit_code}", f"time: {r.duration_s:.2f} s"]
    parts.append("stdout:\n" + (truncate(r.stdout, cfg.max_output_chars) if r.stdout else "(empty)"))
    if r.stderr:
        parts.append("stderr:\n" + truncate(r.stderr, cfg.max_output_chars // 2))
    return "\n".join(parts)


def _show(text: str, limit: int) -> str:
    text = truncate(text, limit)
    return text if "\n" not in text.strip() else "\n" + text


def make_tools(task: AgentTask, cfg: SandboxCfg, log: ToolLog, agent: str,
               budget: ToolBudget | None = None) -> list[Callable[..., str]]:
    specs = tool_specs(task, cfg)
    per_field = max(200, cfg.max_output_chars // 4)

    def _record(tool: str, start: float, status: str, code: object, **detail) -> None:
        log.add(ToolCallRecord(agent, tool, start, time.time() - start, status,
                               len(code) if isinstance(code, str) else 0, detail))

    def _over_limit(tool: str, start: float, code: object) -> str | None:
        if budget is None or budget.take(agent):
            return None
        _record(tool, start, "call_limit", code)
        return CALL_LIMIT_MSG.format(limit=budget.per_turn)

    def _unexpected(tool: str, start: float, code: object, unexpected: dict) -> str:
        if code is None and set(unexpected) == {RAW_ARGUMENTS} and isinstance(unexpected[RAW_ARGUMENTS], str):
            _record(tool, start, "bad_arguments", None, invalid_json=True)
            return f"Error: the arguments of {tool} are not valid JSON; send a JSON object with the arguments."
        _record(tool, start, "bad_arguments", code, unexpected=sorted(unexpected))
        allowed = ", ".join(specs[tool]["parameters"]["properties"])
        return f"Error: unknown argument(s) {', '.join(sorted(unexpected))}; allowed arguments: {allowed}."

    def run_python(code: str | None = None, stdin: str = "", stdin_generator: str = "", **unexpected) -> str:
        start = time.time()
        if (limited := _over_limit("run_python", start, code)) is not None:
            return limited
        if unexpected:
            return _unexpected("run_python", start, code, unexpected)
        if not isinstance(code, str) or not code.strip():
            _record("run_python", start, "bad_arguments", code)
            return "Error: `code` must be a non-empty Python program."
        try:
            gen_note = ""
            if stdin_generator and str(stdin_generator).strip():
                g = execute(str(stdin_generator), cfg)
                if not g.ok:
                    _record("run_python", start, "ok", code, generator=g.status)
                    return "The input generator failed, so the program was not run.\n" + _describe(
                        g, cfg, cfg.exec_timeout_s)
                stdin = g.stdout
                gen_note = f"input generator: ok, {g.duration_s:.2f} s, {len(stdin)} characters of input\n"
            r = execute(code, cfg, stdin=str(stdin or ""))
            _record("run_python", start, "ok", code, result=r.status, generator=bool(gen_note))
            return gen_note + _describe(r, cfg, cfg.exec_timeout_s)
        except Exception as e:  # noqa: BLE001 (błąd po naszej stronie: zapisujemy i oddajemy modelowi komunikat)
            _record("run_python", start, "tool_exception", code, error=repr(e))
            return f"Tool error: {e!r}"

    def run_tests(code: str | None = None, **unexpected) -> str:
        start = time.time()
        if (limited := _over_limit("run_tests", start, code)) is not None:
            return limited
        if unexpected:
            return _unexpected("run_tests", start, code, unexpected)
        if not isinstance(code, str) or not code.strip():
            _record("run_tests", start, "bad_arguments", code)
            return "Error: `code` must be the complete solution code."
        try:
            res = _run_tests(code, task, task.public_tests, cfg, stop_on_failure=False)
            n_pass = sum(o.verdict == "pass" for o in res.outcomes)
            _record("run_tests", start, "ok", code, passed=n_pass, total=res.n_tests,
                    verdicts=[o.verdict for o in res.outcomes])
            lines = [f"Example tests: {n_pass}/{res.n_tests} passed"]
            for o, t in zip(res.outcomes, task.public_tests, strict=True):
                lines.append(f"Test {o.index + 1}: {o.verdict} ({o.duration_s:.2f} s)")
                if o.verdict == "pass":
                    continue
                lines.append("  input: " + _show(t.input, per_field))
                lines.append("  expected output: " + _show(t.output, per_field))
                if o.verdict in ("wrong_answer", "runtime_error") or o.output:
                    lines.append("  your output: " + _show(o.output or "(empty)", per_field))
                if o.message:
                    lines.append("  note: " + o.message)
                if o.stderr:
                    lines.append("  stderr: " + _show(o.stderr, per_field))
            return "\n".join(lines)
        except Exception as e:  # noqa: BLE001
            _record("run_tests", start, "tool_exception", code, error=repr(e))
            return f"Tool error: {e!r}"

    # Brak `code`, nieznany argument albo zepsuty JSON nie kończy się wyjątkiem (TypeError), tylko komunikatem dla modelu
    # i wpisem `bad_arguments`, niezależnie od frameworka. Frameworki, które budują schemat z sygnatury,
    # widzą sygnaturę zgodną z `tool_specs` (bez **unexpected, `code` wymagane).
    P = inspect.Parameter
    run_python.__signature__ = inspect.Signature([
        P("code", P.POSITIONAL_OR_KEYWORD, annotation=str),
        P("stdin", P.POSITIONAL_OR_KEYWORD, default="", annotation=str),
        P("stdin_generator", P.POSITIONAL_OR_KEYWORD, default="", annotation=str),
    ], return_annotation=str)
    run_tests.__signature__ = inspect.Signature([P("code", P.POSITIONAL_OR_KEYWORD, annotation=str)],
                                                return_annotation=str)
    run_python.__annotations__ = {"code": str, "stdin": str, "stdin_generator": str, "return": str}
    run_tests.__annotations__ = {"code": str, "return": str}  # dla typing.get_type_hints
    run_python.__doc__ = specs["run_python"]["description"]
    run_tests.__doc__ = specs["run_tests"]["description"]
    return [run_python, run_tests]
