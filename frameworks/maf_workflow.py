"""Konfiguracja 2: Microsoft Agent Framework, workflow, orkiestracja jawna (ten sam przepływ co LangGraph).

Workflow (WorkflowBuilder, trzy executory z agentami MAF):

    planner -> executor -> verifier -> koniec        (verdict pass albo limit iteracji)
                  ^            |
                  \\------------/                    (verdict fail: uwagi Weryfikatora jako nowa wiadomość)

- planner: agent bez narzędzi (PLANNER_SYSTEM), jedno zapytanie; plan trafia do pierwszej wiadomości Wykonawcy.
- executor: agent z narzędziami run_python i run_tests; pętlę model <-> narzędzia wykonuje MAF (function
  invocation), aż model odpowie bez wywołania narzędzia. Ta odpowiedź to zgłoszenie programu (ctx.submission).
  Jedna sesja (AgentSession) przez cały przebieg: poprawki widzą wcześniejsze próby.
- verifier: agent z tymi samymi narzędziami; w każdej iteracji nowa sesja (niezależna ocena; widzi treść
  zadania i program, nie widzi rozmowy Wykonawcy ani poprzednich werdyktów). Odpowiedź to werdykt (ctx.verdict).
- Zgłoszenie bez bloku kodu też idzie do Weryfikatora (pusty program); to zużywa iterację.

Ujednolicenie z LangGraph:
- Limity: liczbę zapytań pilnuje proxy, czas runner. Wewnętrzne limity MAF (superkroki workflow, rundy
  function invocation, kolejne błędy narzędzi) ustawiamy wysoko, żeby nie były osobnym, niejawnym limitem.
- Klient OpenAI z max_retries=0 (jak ChatOpenAI w LangGraph).
- Narzędzia: schemat z bench/tools.py podany wprost (FunctionTool z input_model=dict). MAF sprawdza wtedy
  wymagane argumenty i typy przed wywołaniem funkcji; wyłączamy to (_PassThroughTool), żeby każde wywołanie
  trafiało do naszej funkcji, jak w LangGraph (słownikowy schemat nie jest tam walidowany). Argumenty
  niebędące poprawnym JSON-em MAF przekazuje jako jedyny argument `raw`; narzędzie odpowiada wtedy tym samym
  komunikatem co w LangGraph. Nieznana nazwa narzędzia: komunikat MAF (zachowanie frameworka; proxy liczy
  takie wywołania jednakowo we wszystkich konfiguracjach).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from agent_framework import Agent, FunctionTool, Workflow, WorkflowBuilder, WorkflowContext, executor
from agent_framework.openai import OpenAIChatCompletionClient
from openai import AsyncOpenAI

from bench.context import RunContext
from bench.prompts import (
    EXECUTOR_SYSTEM,
    PLANNER_SYSTEM,
    executor_message,
    planner_message,
    repair_message,
    verifier_message,
    verifier_system,
)

HIGH_LIMIT = 10_000


class _PassThroughTool(FunctionTool):
    """FunctionTool bez walidacji argumentów: błędne argumenty obsługuje i liczy wspólne narzędzie."""

    def _prepare_arguments(self, arguments: Any) -> dict[str, Any]:
        if arguments is None:
            return {}
        if isinstance(arguments, Mapping):
            return dict(arguments)
        return super()._prepare_arguments(arguments)


def _tools(ctx: RunContext, agent: str) -> list[FunctionTool]:
    specs = ctx.tool_specs()
    return [_PassThroughTool(func=fn, name=fn.__name__, description=specs[fn.__name__]["description"],
                             input_model=specs[fn.__name__]["parameters"])
            for fn in ctx.tools(agent)]


def build_workflow(ctx: RunContext, client: OpenAIChatCompletionClient) -> Workflow:
    planner_agent = Agent(client=client, instructions=PLANNER_SYSTEM, name="planner")
    executor_agent = Agent(client=client, instructions=EXECUTOR_SYSTEM, name="executor",
                           tools=_tools(ctx, "executor"))
    verifier_agent = Agent(client=client, instructions=verifier_system(ctx.cfg.sandbox), name="verifier",
                           tools=_tools(ctx, "verifier"))
    executor_session = executor_agent.create_session()

    @executor
    async def planner(question: str, workflow: WorkflowContext[str]) -> None:
        plan = (await planner_agent.run(question)).text
        ctx.note("plan", text=plan)
        await workflow.send_message(executor_message(ctx.task, plan))

    @executor(id="executor")
    async def solve(prompt: str, workflow: WorkflowContext[str]) -> None:
        response = await executor_agent.run(prompt, session=executor_session)
        code = ctx.submission(response.text)
        await workflow.send_message(code or "")

    @executor
    async def verifier(code: str, workflow: WorkflowContext[str, bool]) -> None:
        response = await verifier_agent.run(verifier_message(ctx.task, code), session=verifier_agent.create_session())
        verdict = ctx.verdict(response.text)
        if verdict.passed or ctx.iterations >= ctx.max_iterations:
            await workflow.yield_output(True)
        else:
            feedback = verdict.feedback.strip() or "(the Verifier gave no feedback)"
            await workflow.send_message(repair_message(feedback))

    return (
        WorkflowBuilder(start_executor=planner, max_iterations=HIGH_LIMIT, output_from=[verifier])
        .add_edge(planner, solve)
        .add_edge(solve, verifier)
        .add_edge(verifier, solve)
        .build()
    )


async def _run(ctx: RunContext) -> None:
    openai_client = AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key, max_retries=0)
    async with OpenAIChatCompletionClient(
        model=ctx.model, async_client=openai_client,
        function_invocation_configuration={"max_iterations": HIGH_LIMIT,
                                           "max_consecutive_errors_per_request": HIGH_LIMIT},
    ) as client:
        result = await build_workflow(ctx, client).run(planner_message(ctx.task))
        if not result.get_outputs():
            raise RuntimeError("MAF workflow stopped before the Verifier reached a terminal verdict")


def run(ctx: RunContext) -> None:
    asyncio.run(_run(ctx))
