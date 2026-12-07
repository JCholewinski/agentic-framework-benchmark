"""Konfiguracja 2: jawny workflow Microsoft Agent Framework.

Koordynator przekazuje plan Wykonawcy, który zachowuje historię rozmowy przez cały przebieg.
Weryfikator zaczyna nową rozmowę dla każdego zgłoszenia i odsyła uwagi do Wykonawcy po fail.
Werdykt pass albo osiągnięcie limitu iteracji kończy workflow.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from agent_framework import Content, Message, Workflow, WorkflowBuilder, WorkflowContext, executor
from agent_framework.openai import OpenAIChatCompletionClient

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

# Limit superkroków ma być wyższy od limitów roboczych egzekwowanych przez runner i proxy.
WORKFLOW_MAX_ITERATIONS = 10_000


async def _tool_result(call: Content, tools: dict[str, Callable[..., str]]) -> Message:
    if not call.call_id:
        raise ValueError("Function call has no ID")
    tool = tools.get(call.name or "")
    if tool is None:
        result = f"Error: unknown tool {call.name!r}. Available tools: {', '.join(tools)}."
    else:
        result = await asyncio.to_thread(tool, **(call.parse_arguments() or {}))
    return Message("tool", [Content.from_function_result(call.call_id, result=result)])


def build_workflow(ctx: RunContext, client: OpenAIChatCompletionClient) -> Workflow:
    tool_specs = [{"type": "function", "function": {"name": name, **spec}} for name, spec in ctx.tool_specs().items()]
    executor_tools = {fn.__name__: fn for fn in ctx.tools("executor")}
    verifier_tools = {fn.__name__: fn for fn in ctx.tools("verifier")}
    executor_history = [Message("system", [EXECUTOR_SYSTEM])]
    verifier_prompt = verifier_system(ctx.cfg.sandbox)

    async def turn(history: list[Message], tools: dict[str, Callable[..., str]]) -> str:
        while True:
            response = await client.get_response(history, options={"tools": tool_specs})
            message = response.messages[-1]
            history.append(message)
            calls = [content for content in message.contents if content.type == "function_call"]
            if not calls:
                return message.text
            history.extend(await asyncio.gather(*(_tool_result(call, tools) for call in calls)))

    @executor
    async def planner(question: str, workflow: WorkflowContext[str]) -> None:
        response = await client.get_response([Message("system", [PLANNER_SYSTEM]), Message("user", [question])])
        plan = response.text
        ctx.note("plan", text=plan)
        await workflow.send_message(executor_message(ctx.task, plan))

    @executor(id="executor")
    async def solve(prompt: str, workflow: WorkflowContext[str]) -> None:
        executor_history.append(Message("user", [prompt]))
        code = ctx.submission(await turn(executor_history, executor_tools))
        await workflow.send_message(code or "")

    @executor
    async def verifier(code: str, workflow: WorkflowContext[str, bool]) -> None:
        history = [Message("system", [verifier_prompt]), Message("user", [verifier_message(ctx.task, code)])]
        verdict = ctx.verdict(await turn(history, verifier_tools))
        if verdict.passed or ctx.iterations >= ctx.max_iterations:
            await workflow.yield_output(True)
        else:
            feedback = verdict.feedback.strip() or "(the Verifier gave no feedback)"
            await workflow.send_message(repair_message(feedback))

    return (
        WorkflowBuilder(start_executor=planner, max_iterations=WORKFLOW_MAX_ITERATIONS, output_from=[verifier])
        .add_edge(planner, solve)
        .add_edge(solve, verifier)
        .add_edge(verifier, solve)
        .build()
    )


async def _run(ctx: RunContext) -> None:
    # Wspólne narzędzia same zwracają i logują błędy argumentów. Automatyczna
    # walidacja MAF odrzuciłaby część wywołań przed dotarciem do tych funkcji.
    async with OpenAIChatCompletionClient(
        model=ctx.model, base_url=ctx.base_url, api_key=ctx.api_key,
        function_invocation_configuration={"enabled": False},
    ) as client:
        workflow = build_workflow(ctx, client)
        result = await workflow.run(planner_message(ctx.task))
        if not result.get_outputs():
            raise RuntimeError("MAF workflow stopped before the Verifier reached a terminal verdict")


def run(ctx: RunContext) -> None:
    asyncio.run(_run(ctx))
