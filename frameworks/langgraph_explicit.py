"""Konfiguracja 1: LangGraph, graf stanów, orkiestracja jawna (kolejność ról wyznacza kod, nie model).

Graf (jeden StateGraph, komponenty LangGraph: StateGraph, ToolNode, reducer add_messages):

    planner -> executor <-> executor_tools
                  |
                submit -> verifier <-> verifier_tools
                              |
                            judge -> END            (verdict pass albo limit iteracji)
                              \\-> executor         (verdict fail: uwagi Weryfikatora jako nowa wiadomość)

- planner: jedno zapytanie bez narzędzi (PLANNER_SYSTEM); plan trafia do pierwszej wiadomości Wykonawcy.
- executor: model z narzędziami run_python i run_tests; pętla model <-> ToolNode, aż model odpowie bez
  wywołania narzędzia. Ta odpowiedź to zgłoszenie programu (ctx.submission). Wykonawca ma jedną rozmowę przez
  cały przebieg (poprawki widzą wcześniejsze próby).
- verifier: przy każdej iteracji nowa rozmowa (niezależna ocena; widzi treść zadania i program, nie widzi
  rozmowy Wykonawcy ani poprzednich werdyktów). Odpowiedź bez wywołania narzędzia to werdykt (ctx.verdict).
- judge: pass -> koniec; fail (także `invalid`) -> poprawka, o ile ctx.iterations < limits.max_iterations.
- Zgłoszenie bez bloku kodu też idzie do Weryfikatora (pusty program); to zużywa iterację.

Limity: liczbę zapytań do modelu pilnuje proxy (limits.max_llm_calls), czas runner. recursion_limit LangGraph
ustawiamy wysoko, żeby nie był osobnym, niejawnym limitem tej konfiguracji.
ChatOpenAI z ustawieniami domyślnymi (sampling nadpisuje proxy), poza max_retries=0 (jak w MAF workflow:
ponawianie nie ukrywa błędów; błąd połączenia to infra_error w runnerze).

Narzędzia (wspólne z MAF workflow, bench/tools.py): wykonuje je ToolNode. Schemat to słownik JSON Schema,
więc LangChain nie waliduje argumentów i każde wywołanie (także bez `code` albo z nieznanym argumentem)
trafia do naszej funkcji. Wywołania z argumentami, których nie da się odczytać jako JSON (`invalid_tool_calls`),
ToolNode pomija; obsługujemy je sami, wołając narzędzie z jedynym argumentem `raw` (tak robi MAF), więc
model dostaje ten sam komunikat co w MAF workflow. Nieznana nazwa narzędzia: komunikat ToolNode (zachowanie
frameworka; proxy liczy takie wywołania jednakowo we wszystkich konfiguracjach).
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.prebuilt import ToolNode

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
from bench.tools import RAW_ARGUMENTS

RECURSION_LIMIT = 10_000


class State(TypedDict):
    executor_messages: Annotated[list[AnyMessage], add_messages]
    verifier_messages: Annotated[list[AnyMessage], add_messages]
    done: bool


def _tools(ctx: RunContext, agent: str) -> list[StructuredTool]:
    specs = ctx.tool_specs()
    return [StructuredTool.from_function(func=fn, name=fn.__name__, description=specs[fn.__name__]["description"],
                                         args_schema=specs[fn.__name__]["parameters"])
            for fn in ctx.tools(agent)]


def _text(msg: AnyMessage) -> str:
    return msg.content if isinstance(msg.content, str) else (msg.text() if hasattr(msg, "text") else str(msg.content))


def build_graph(ctx: RunContext):
    llm = ChatOpenAI(model=ctx.model, base_url=ctx.base_url, api_key=ctx.api_key, max_retries=0)
    exec_tools, ver_tools = _tools(ctx, "executor"), _tools(ctx, "verifier")
    exec_llm, ver_llm = llm.bind_tools(exec_tools), llm.bind_tools(ver_tools)
    ver_system = verifier_system(ctx.cfg.sandbox)

    def planner(state: State) -> dict:
        plan = _text(llm.invoke([SystemMessage(PLANNER_SYSTEM), HumanMessage(planner_message(ctx.task))]))
        ctx.note("plan", text=plan)
        return {"executor_messages": [HumanMessage(executor_message(ctx.task, plan))]}

    def executor(state: State) -> dict:
        return {"executor_messages": [exec_llm.invoke([SystemMessage(EXECUTOR_SYSTEM), *state["executor_messages"]])]}

    def submit(state: State) -> dict:
        code = ctx.submission(_text(state["executor_messages"][-1]))
        return {"verifier_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES),
                                      HumanMessage(verifier_message(ctx.task, code or ""))]}

    def verifier(state: State) -> dict:
        return {"verifier_messages": [ver_llm.invoke([SystemMessage(ver_system), *state["verifier_messages"]])]}

    def judge(state: State) -> dict:
        v = ctx.verdict(_text(state["verifier_messages"][-1]))
        if v.passed or ctx.iterations >= ctx.max_iterations:
            return {"done": True}
        feedback = v.feedback.strip() or "(the Verifier gave no feedback)"
        return {"done": False, "executor_messages": [HumanMessage(repair_message(feedback))]}

    def after_model(key: str, tools_node: str, next_node: str):
        def route(state: State) -> str:
            last = state[key][-1]
            calls = isinstance(last, AIMessage) and (last.tool_calls or last.invalid_tool_calls)
            return tools_node if calls else next_node
        return route

    def tools_node(key: str, tools: list[StructuredTool]):
        node = ToolNode(tools, messages_key=key)
        by_name = {t.name: t.func for t in tools}

        def run_tools(state: State, config: RunnableConfig) -> dict:
            last = state[key][-1]
            out = node.invoke(state, config)[key] if last.tool_calls else []
            for bad in last.invalid_tool_calls:
                fn = by_name.get(bad.get("name") or "")
                content = (fn(**{RAW_ARGUMENTS: bad.get("args") or ""}) if fn else
                           f"Error: {bad.get('name')} is not a valid tool, try one of [{', '.join(by_name)}].")
                out.append(ToolMessage(content, tool_call_id=bad.get("id") or "", name=bad.get("name") or "",
                                       status="error"))
            return {key: out}
        return run_tools

    def after_judge(state: State) -> Literal["executor", "__end__"]:
        return END if state["done"] else "executor"

    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_node("executor_tools", tools_node("executor_messages", exec_tools))
    g.add_node("submit", submit)
    g.add_node("verifier", verifier)
    g.add_node("verifier_tools", tools_node("verifier_messages", ver_tools))
    g.add_node("judge", judge)
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_conditional_edges("executor", after_model("executor_messages", "executor_tools", "submit"),
                            ["executor_tools", "submit"])
    g.add_edge("executor_tools", "executor")
    g.add_edge("submit", "verifier")
    g.add_conditional_edges("verifier", after_model("verifier_messages", "verifier_tools", "judge"),
                            ["verifier_tools", "judge"])
    g.add_edge("verifier_tools", "verifier")
    g.add_conditional_edges("judge", after_judge, ["executor", END])
    return g.compile()


def run(ctx: RunContext) -> None:
    graph = build_graph(ctx)
    state = graph.invoke({"executor_messages": [], "verifier_messages": [], "done": False},
                         {"recursion_limit": RECURSION_LIMIT})
    if not state.get("done"):
        raise RuntimeError("LangGraph graph stopped before the Verifier reached a terminal verdict")
