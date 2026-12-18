"""Konfiguracja 3: CrewAI, proces hierarchiczny, orkiestracja delegowana (kolejność ról wybiera model-menedżer).

Crew(process=hierarchical) z jednym zadaniem (Task) i dwoma agentami:

- menedżer: wbudowany menedżer CrewAI (rola, cel i historia z tłumaczeń CrewAI, jak przy `manager_llm`)
  z wbudowanymi narzędziami delegowania („Delegate work to coworker”, „Ask question to coworker”).
  Podajemy go jako `manager_agent` tylko po to, żeby podnieść jego wewnętrzne limity (niżej). Dostaje
  zadanie manager_task() (bench/prompts.py, D2) i pełni rolę Koordynatora.
- Executor i Verifier: role = nazwy ról, `goal` = opis roli (D1), `backstory` = nasz prompt roli
  (EXECUTOR_SYSTEM, verifier_system); CrewAI składa z nich swój prompt systemowy. Narzędzia run_python
  i run_tests; bez delegowania. Każde zlecenie menedżera to nowe zadanie CrewAI (agent nie pamięta
  poprzednich zleceń; widzi tylko to, co menedżer przekazał w zleceniu i kontekście).

Zdarzenia (iteracje, zgłoszenia, werdykty, program końcowy): frameworks/_delegated.py, przez nadpisane
Agent.execute_task (tę metodę wołają narzędzia delegowania).

Ujednolicenie z pozostałymi konfiguracjami:
- Klient OpenAI z max_retries=0; agenci z max_retry_limit=0 (CrewAI nie ponawia zadania po błędzie).
- Wewnętrzne limity wysoko: max_iter (liczba kroków agenta, po której CrewAI wymusza odpowiedź końcową)
  dla wszystkich agentów, także menedżera. Liczbę zapytań pilnuje proxy, czas runner, iteracje monitor.
- respect_context_window=False: CrewAI domyślnie streszcza rozmowę po przekroczeniu kontekstu; wyłączamy,
  żeby przekroczenie kontekstu było statusem `context_overflow`, jak w innych konfiguracjach.
- Bez pamięci, cache narzędzi (zwracałby zapamiętany wynik bez uruchomienia kodu), planowania, telemetrii
  i tracingu.
- Narzędzia: CrewAI wysyła schemat w trybie strict (wszystkie argumenty wymagane, additionalProperties
  false). Podmieniamy schemat naszych narzędzi na ten z bench/tools.py (_LLM), więc model widzi to samo co
  w innych konfiguracjach; narzędzia delegowania zostają ze schematem CrewAI. Argumenty trafiają do naszej
  funkcji bez walidacji CrewAI (_Tool._validate_kwargs), więc błędne argumenty liczy wspólne narzędzie.
  Argumenty niebędące poprawnym JSON-em i nieznaną nazwę narzędzia obsługuje CrewAI swoim komunikatem,
  zanim wywoła narzędzie (zachowanie frameworka; proxy liczy takie wywołania jednakowo).
"""

from __future__ import annotations

import os

for _var, _value in (("CREWAI_DISABLE_TELEMETRY", "true"), ("OTEL_SDK_DISABLED", "true"),
                     ("CREWAI_TRACING_ENABLED", "false"), ("CREWAI_DISABLE_TRACKING", "true")):
    os.environ.setdefault(_var, _value)

from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.tools import BaseTool
from crewai.utilities.i18n import I18N_DEFAULT
from pydantic import Field, PrivateAttr, create_model

from bench.context import RunContext
from bench.prompts import (
    EXECUTOR_DESCRIPTION,
    EXECUTOR_SYSTEM,
    MANAGER_EXPECTED_OUTPUT,
    VERIFIER_DESCRIPTION,
    manager_task,
    verifier_system,
)
from frameworks._delegated import HIGH_LIMIT, DelegationMonitor

EXECUTOR, VERIFIER = "Executor", "Verifier"


class _LLM(OpenAICompletion):
    """Klient OpenAI CrewAI; schematy naszych narzędzi wysyła dokładnie tak, jak w bench/tools.py."""

    _specs: dict[str, dict] = PrivateAttr(default_factory=dict)

    def _convert_tools_for_interference(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted = super()._convert_tools_for_interference(tools)
        for tool in converted:
            spec = self._specs.get(tool["function"]["name"])
            if spec is not None:
                tool["function"] = {"name": tool["function"]["name"], "description": spec["description"],
                                    "parameters": spec["parameters"]}
        return converted


class _Tool(BaseTool):
    """Narzędzie CrewAI wołające naszą funkcję z argumentami bez walidacji."""

    func: Any = Field(exclude=True)

    def _validate_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        return kwargs

    def _run(self, *args: Any, **kwargs: Any) -> str:
        return self.func(*args, **kwargs)


def _args_model(name: str, parameters: dict):
    """Model argumentów dla wewnętrznych opisów CrewAI (na wywołanie trafia schemat z bench/tools.py)."""
    required = set(parameters.get("required", []))
    fields = {key: (str, Field(... if key in required else "", description=prop.get("description", "")))
              for key, prop in parameters["properties"].items()}
    return create_model(f"{name}_args", **fields)


def _tools(ctx: RunContext, agent: str) -> list[BaseTool]:
    specs = ctx.tool_specs()
    return [_Tool(name=fn.__name__, description=specs[fn.__name__]["description"], func=fn,
                  args_schema=_args_model(fn.__name__, specs[fn.__name__]["parameters"]))
            for fn in ctx.tools(agent)]


class _Worker(Agent):
    """Agent CrewAI, który zgłasza zdarzenia przebiegu do monitora (Wykonawca albo Weryfikator)."""

    _monitor: DelegationMonitor | None = PrivateAttr(default=None)

    def execute_task(self, task: Task, context: str | None = None, tools: list[BaseTool] | None = None) -> Any:
        monitor = self._monitor
        if self.role == VERIFIER:
            visible = "\n\n".join(part for part in (task.description, context) if part)
            monitor.verifier_start(visible)
        result = super().execute_task(task, context, tools)
        text = result if isinstance(result, str) else str(result)
        if self.role == EXECUTOR:
            monitor.executor_done(text)
        elif monitor.verifier_done(text):
            monitor.block_forever()
        return result


def build_crew(ctx: RunContext, monitor: DelegationMonitor) -> Crew:
    llm = _LLM(model=ctx.model, base_url=ctx.base_url, api_key=ctx.api_key, max_retries=0)
    llm._specs = ctx.tool_specs()
    common = {"llm": llm, "allow_delegation": False, "max_iter": HIGH_LIMIT, "max_retry_limit": 0,
              "respect_context_window": False, "cache": False, "verbose": False}
    executor = _Worker(role=EXECUTOR, goal=EXECUTOR_DESCRIPTION, backstory=EXECUTOR_SYSTEM,
                       tools=_tools(ctx, "executor"), **common)
    verifier = _Worker(role=VERIFIER, goal=VERIFIER_DESCRIPTION, backstory=verifier_system(ctx.cfg.sandbox),
                       tools=_tools(ctx, "verifier"), **common)
    for worker in (executor, verifier):
        worker._monitor = monitor
    manager = Agent(
        role=I18N_DEFAULT.retrieve("hierarchical_manager_agent", "role"),
        goal=I18N_DEFAULT.retrieve("hierarchical_manager_agent", "goal"),
        backstory=I18N_DEFAULT.retrieve("hierarchical_manager_agent", "backstory"),
        llm=llm, allow_delegation=True, max_iter=HIGH_LIMIT, max_retry_limit=0,
        respect_context_window=False, cache=False, verbose=False,
    )
    task = Task(description=manager_task(ctx.task, ctx.max_iterations), expected_output=MANAGER_EXPECTED_OUTPUT)
    return Crew(agents=[executor, verifier], tasks=[task], process=Process.hierarchical, manager_agent=manager,
                memory=False, cache=False, planning=False, tracing=False, verbose=False)


def run(ctx: RunContext) -> None:
    monitor = DelegationMonitor(ctx)
    crew = build_crew(ctx, monitor)
    output = monitor.run(crew.kickoff)
    if output is not None:
        ctx.note("manager_final", text=getattr(output, "raw", str(output)))
