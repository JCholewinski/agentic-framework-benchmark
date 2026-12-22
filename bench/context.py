"""Kontekst przebiegu: to, co runner daje implementacji frameworka (proces potomny runnera).

Każda konfiguracja w `frameworks/<nazwa>.py` definiuje

    def run(ctx: RunContext) -> None

i korzysta wyłącznie z tego, co daje `ctx`:
  ctx.task                zadanie bez ukrytych testów (AgentTask)
  ctx.base_url, ctx.api_key, ctx.model
                          endpoint OpenAI dla tego przebiegu (przez proxy: tokeny, sampling, seed, limit zapytań)
  ctx.tools(agent)        narzędzia run_python, run_tests (zwykłe funkcje; agent = "executor" / "verifier")
  ctx.tool_specs()        nazwy, opisy i schematy narzędzi (gdy framework potrzebuje ich osobno)
  ctx.max_iterations      limit iteracji poprawek (z configu)

i zgłasza zdarzenia, z których runner liczy metryki (iteracje liczymy z tych zdarzeń, nie z liczników frameworka):
  ctx.submission(text)    Wykonawca przekazuje program Weryfikatorowi: tekst odpowiedzi (program = ostatni blok
                          kodu) albo `code=` sam kod; zwraca program (None, gdy w tekście nie ma bloku kodu)
  ctx.verdict(text)       odpowiedź Weryfikatora o ostatnim zgłoszonym programie; zwraca odczytany werdykt
                          (format `invalid` = `fail`); jedna iteracja = jeden werdykt
  ctx.final(text)         opcjonalnie: program końcowy, tekst albo `code=` (domyślnie ostatni zgłoszony program)
  ctx.note(kind, **data)  dowolna informacja do logu przebiegu (np. plan Koordynatora)

Wyjątki z `run` łapie runner (status przebiegu ustala na podstawie wyjątku i podsumowania z proxy).
Zdarzenia trafiają od razu do pliku, więc po przekroczeniu limitu czasu runner ma wszystko do tej chwili.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from bench.config import Config
from bench.parsing import Verdict, extract_code, parse_verdict
from bench.tasks import AgentTask
from bench.tools import ToolBudget, ToolCallRecord, ToolLog, make_tools, tool_specs


class EventLog:
    """Zdarzenia przebiegu w JSONL (dopisywane i zapisywane na bieżąco; wątkobezpieczne)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, kind: str, **data) -> None:
        line = json.dumps({"t": time.time(), "kind": kind, **data}, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    @staticmethod
    def read(path: str | Path) -> list[dict]:
        p = Path(path)
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # ostatnia linia może być ucięta, gdy proces zabito w trakcie zapisu
        return out


class _LoggedTools(ToolLog):
    def __init__(self, events: EventLog) -> None:
        super().__init__()
        self._events = events

    def add(self, rec: ToolCallRecord) -> None:
        super().add(rec)
        self._events.write("tool", **asdict(rec))


class RunContext:
    def __init__(self, task: AgentTask, cfg: Config, run_id: str, seed: int, events: EventLog) -> None:
        self.task = task
        self.cfg = cfg
        self.run_id = run_id
        self.seed = seed
        self.events = events
        self.base_url = cfg.proxy_base_url(run_id)
        self.api_key = cfg.endpoints.api_key
        self.model = cfg.model.served_name
        self.max_iterations = cfg.limits.max_iterations
        self.tool_log = _LoggedTools(events)
        self.tool_budget = ToolBudget(cfg.limits.max_tool_calls_per_turn)
        self._lock = threading.Lock()
        self._submissions = 0
        self._verdicts = 0

    # --- narzędzia ------------------------------------------------------------------------------
    def tools(self, agent: str) -> list[Callable[..., str]]:
        return make_tools(self.task, self.cfg.sandbox, self.tool_log, agent, self.tool_budget)

    def tool_specs(self) -> dict[str, dict]:
        return tool_specs(self.task, self.cfg.sandbox)

    # --- zdarzenia ------------------------------------------------------------------------------
    @property
    def iterations(self) -> int:
        return self._verdicts

    def submission(self, text: str | None = None, *, code: str | None = None, agent: str = "executor") -> str | None:
        if code is None:
            code = extract_code(text)
        self.tool_budget.reset("executor")  # koniec tury Wykonawcy
        with self._lock:
            self._submissions += 1
            n = self._submissions
        self.events.write("submission", index=n, agent=agent, code=code, has_code=code is not None,
                          text=text)
        return code

    def verdict(self, text: str | None) -> Verdict:
        v = parse_verdict(text)
        self.tool_budget.reset("verifier")  # koniec tury Weryfikatora
        with self._lock:
            self._verdicts += 1
            n, sub = self._verdicts, self._submissions
        self.events.write("verdict", iteration=n, submission=sub or None, **v.to_dict())
        return v

    def final(self, text: str | None = None, *, code: str | None = None) -> str | None:
        if code is None:
            code = extract_code(text)
        self.tool_budget.reset("executor")  # koniec tury Wykonawcy (orkiestracja delegowana)
        self.events.write("final", code=code)
        return code

    def note(self, kind: str, **data) -> None:
        self.events.write("note", note=kind, **data)
