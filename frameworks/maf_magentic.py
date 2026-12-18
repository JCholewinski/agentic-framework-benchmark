"""Konfiguracja 4: Microsoft Agent Framework, magentic, orkiestracja delegowana (ten sam framework co konfiguracja 2).

MagenticBuilder z wbudowanym menedżerem (StandardMagenticManager z wbudowanymi promptami MAF: fakty i plan
zadania, w każdej rundzie „progress ledger” w JSON z wyborem następnego agenta i poleceniem, odpowiedź
końcowa) i dwoma uczestnikami:

- Executor: agent MAF z EXECUTOR_SYSTEM, opisem D1 i narzędziami run_python, run_tests.
- Verifier: agent MAF z verifier_system, opisem D1 i tymi samymi narzędziami.

Menedżer dostaje zadanie manager_task() (bench/prompts.py, D2) i pełni rolę Koordynatora. W magentic
uczestnicy widzą wspólną rozmowę (MAF rozsyła każdą odpowiedź do wszystkich uczestników) i polecenie
menedżera; każdy ma jedną sesję przez cały przebieg (MAF zeruje sesje przy ponownym planowaniu).

Zdarzenia (iteracje, zgłoszenia, werdykty, program końcowy): frameworks/_delegated.py, przez middleware
agentów MAF. Program, który sprawdza Weryfikator = ostatni blok kodu we wszystkim, co dostał w swojej
sesji (wspólna rozmowa się kumuluje; po ponownym planowaniu, czyli nowej sesji, liczymy od nowa).

Ujednolicenie z pozostałymi konfiguracjami (jak w MAF workflow):
- Klient OpenAI z max_retries=0; rundy function invocation i kolejne błędy narzędzi bez limitu (HIGH_LIMIT).
- Limity magentic: max_round_count i max_reset_count bez limitu (None). max_stall_count zostaje domyślny
  (3): to nie limit, tylko próg, po którym menedżer planuje od nowa (mechanizm frameworka).
- Narzędzia: _PassThroughTool z MAF workflow (schemat z bench/tools.py, bez walidacji argumentów MAF;
  zepsuty JSON trafia do narzędzia jako `raw`).
"""

from __future__ import annotations

import asyncio
from typing import Any

from agent_framework import Agent, AgentContext, AgentMiddleware
from agent_framework.openai import OpenAIChatCompletionClient
from agent_framework_orchestrations import MagenticBuilder
from openai import AsyncOpenAI

from bench.context import RunContext
from bench.prompts import EXECUTOR_DESCRIPTION, EXECUTOR_SYSTEM, VERIFIER_DESCRIPTION, manager_task, verifier_system
from frameworks._delegated import HIGH_LIMIT, DelegationMonitor
from frameworks.maf_workflow import _tools

EXECUTOR, VERIFIER = "Executor", "Verifier"


def _text(messages: Any) -> str:
    return "\n\n".join(m.text for m in messages or [] if getattr(m, "text", ""))


class _Observe(AgentMiddleware):
    """Zgłasza zdarzenia tury Wykonawcy albo Weryfikatora do monitora."""

    def __init__(self, role: str, monitor: DelegationMonitor) -> None:
        self.role = role
        self.monitor = monitor
        self._session_id: str | None = None
        self._seen: list[str] = []  # co Weryfikator dostał w bieżącej sesji

    async def process(self, context: AgentContext, call_next) -> None:
        if self.role == VERIFIER:
            session_id = getattr(context.session, "session_id", None) or str(id(context.session))
            if session_id != self._session_id:
                self._session_id, self._seen = session_id, []
            new = _text(context.messages)
            self._seen.append(new)
            self.monitor.verifier_start("\n\n".join(self._seen), log_text=new)
        await call_next()
        text = getattr(context.result, "text", None)
        if self.role == EXECUTOR:
            self.monitor.executor_done(text)
        elif self.monitor.verifier_done(text):
            await asyncio.Event().wait()  # limit iteracji: wątek frameworka stoi, run() już wraca


def build_workflow(ctx: RunContext, client: OpenAIChatCompletionClient, monitor: DelegationMonitor):
    executor = Agent(client=client, name=EXECUTOR, description=EXECUTOR_DESCRIPTION, instructions=EXECUTOR_SYSTEM,
                     tools=_tools(ctx, "executor"), middleware=[_Observe(EXECUTOR, monitor)])
    verifier = Agent(client=client, name=VERIFIER, description=VERIFIER_DESCRIPTION,
                     instructions=verifier_system(ctx.cfg.sandbox), tools=_tools(ctx, "verifier"),
                     middleware=[_Observe(VERIFIER, monitor)])
    manager = Agent(client=client, name="Manager")
    return MagenticBuilder(participants=[executor, verifier], manager_agent=manager,
                           max_round_count=None, max_reset_count=None).build()


async def _run(ctx: RunContext, monitor: DelegationMonitor) -> None:
    openai_client = AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key, max_retries=0)
    async with OpenAIChatCompletionClient(
        model=ctx.model, async_client=openai_client,
        function_invocation_configuration={"max_iterations": HIGH_LIMIT,
                                           "max_consecutive_errors_per_request": HIGH_LIMIT},
    ) as client:
        result = await build_workflow(ctx, client, monitor).run(manager_task(ctx.task, ctx.max_iterations))
        outputs = result.get_outputs()
        ctx.note("manager_final", text="\n\n".join(getattr(o, "text", str(o)) for o in outputs))


def run(ctx: RunContext) -> None:
    monitor = DelegationMonitor(ctx)
    monitor.run(lambda: asyncio.run(_run(ctx, monitor)))
