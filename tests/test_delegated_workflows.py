"""Konfiguracje delegowane przez runner, proxy i udawany model, który odgrywa wszystkie role, także
wbudowanych menedżerów (CrewAI: narzędzia delegowania; MAF magentic: fakty, plan, progress ledger, odpowiedź
końcowa). Scenariusz: Wykonawca oddaje zły program, Weryfikator go odrzuca, poprawka przechodzi."""

import itertools
import json

import pytest
import yaml
from fastapi import FastAPI

from bench.config import load_config
from bench.context import EventLog, RunContext
from bench.prompts import EXECUTOR_SYSTEM, verifier_system
from bench.proxy import ProxyClient, create_app
from bench.runner import run_one
from bench.tools import tool_specs
from frameworks._delegated import DelegationMonitor, code_blocks
from tests.conftest import ROOT, make_task
from tests.test_runner import _free_port, _serve

GOOD = "a, b = map(int, input().split())\nprint(a + b)"
BAD = "print(0)"
FEEDBACK = "Wrong answer on example 1: prints 0 instead of the sum."
FRAMEWORKS = ["crewai_hierarchical", "maf_magentic"]
_ids = itertools.count()


def _content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if part.get("type") == "text")
    return content or ""


def _all_text(msgs: list[dict]) -> str:
    return "\n\n".join(_content(m) for m in msgs)


def _tool_call(name: str, args: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{next(_ids)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def _program(text: str) -> str:
    blocks = [b for b in code_blocks(text) if b.strip() and b.strip() != "# YOUR CODE HERE"]
    return blocks[-1]


def _executor(msgs: list[dict]) -> dict:
    code = GOOD if "Wrong answer" in _all_text(msgs) else BAD
    if msgs[-1]["role"] == "tool":
        return _say(f"Done.\n```python\n{code}\n```")
    return _tool_call("run_tests", {"code": code})


def _verifier(msgs: list[dict]) -> dict:
    if msgs[-1]["role"] == "tool":
        ok = "1/1 passed" in _content(msgs[-1])
        return _say(json.dumps({"verdict": "pass" if ok else "fail", "feedback": "" if ok else FEEDBACK}))
    return _tool_call("run_tests", {"code": _program(_all_text(msgs[1:]))})


def _state(texts: list[str]) -> tuple[str, str]:
    """Co ostatnio się stało w rozmowie (dla menedżera): start, program Wykonawcy albo werdykt."""
    for text in reversed(texts):
        if '{"verdict": "pass"' in text:
            return "passed", text
        if '{"verdict": "fail"' in text:
            return "failed", text
        if text.startswith("Done."):
            return "program", text
    return "start", ""


def _crewai_manager(body: dict) -> dict:
    msgs = body["messages"]
    delegate = next(t["function"]["name"] for t in body.get("tools", []) if "delegate" in t["function"]["name"])
    state, text = _state([_content(m) for m in msgs if m["role"] == "tool"])
    task = _content(msgs[1])
    if state == "start":
        return _tool_call(delegate, {"task": "Write the program.", "context": task, "coworker": "Executor"})
    if state == "program":
        return _tool_call(delegate, {"task": "Verify this program.", "context": task + "\n\n" + text,
                                     "coworker": "Verifier"})
    if state == "failed":
        return _tool_call(delegate, {"task": "Fix the program.", "context": task + "\n\n" + text,
                                     "coworker": "Executor"})
    return _say(f"Thought: done\nFinal Answer: ```python\n{GOOD}\n```")


def _ledger(satisfied: bool, speaker: str, instruction: str) -> dict:
    item = lambda answer: {"reason": "-", "answer": answer}
    return _say(json.dumps({"is_request_satisfied": item(satisfied), "is_in_loop": item(False),
                            "is_progress_being_made": item(True), "next_speaker": item(speaker),
                            "instruction_or_question": item(instruction)}))


def _magentic_manager(body: dict) -> dict:
    msgs = body["messages"]
    last = _content(msgs[-1])
    if "Below I will present you a request" in last:
        return _say("Facts: read two integers, print the sum.")
    if "we have assembled the following team" in last and "pure JSON" not in last:
        return _say("Plan: Executor writes the program, Verifier checks it.")
    if "pure JSON" in last:
        state, _ = _state([_content(m) for m in msgs[:-1]])
        if state == "passed":
            return _ledger(True, "Executor", "-")
        if state == "program":
            return _ledger(False, "Verifier", "Verify the Executor's program.")
        if state == "failed":
            return _ledger(False, "Executor", "Fix the program using the Verifier's feedback.")
        return _ledger(False, "Executor", "Write the program.")
    return _say(f"```python\n{GOOD}\n```")


def _reply(body: dict, ver_system: str) -> dict:
    msgs = body["messages"]
    system = _content(msgs[0]) if msgs and msgs[0]["role"] == "system" else ""
    if EXECUTOR_SYSTEM in system:
        return _executor(msgs)
    if ver_system in system:
        return _verifier(msgs)
    if "Crew Manager" in system:
        return _crewai_manager(body)
    return _magentic_manager(body)


def _scripted_model(seen: list, ver_system: str) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"data": [{"id": "qwen3.8-27b"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        seen.append(body)
        msg = _reply(body, ver_system)
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}

    return app


@pytest.fixture
def env(tmp_path, request):
    max_iterations = getattr(request, "param", 3)
    base = load_config(ROOT / "configs" / "pilot.yaml").model_dump()
    vllm_port, proxy_port = _free_port(), _free_port()
    base["vllm"]["port"] = vllm_port
    base["endpoints"]["proxy_port"] = proxy_port
    base["proxy"]["log_dir"] = str(tmp_path / "proxy")
    base["output"]["results_dir"] = str(tmp_path / "results")
    base["limits"]["max_iterations"] = max_iterations
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    cfg = load_config(cfg_path)
    seen: list = []
    servers = [_serve(_scripted_model(seen, verifier_system(cfg.sandbox)), vllm_port),
               _serve(create_app(cfg), proxy_port)]
    yield cfg, str(cfg_path), tmp_path / "batch", ProxyClient(cfg), seen
    for s in servers:
        s.should_exit = True


def _calls_with(seen: list, marker: str) -> list[list[dict]]:
    return [b["messages"] for b in seen if b["messages"] and marker in _content(b["messages"][0])]


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_delegated_repair_loop(env, framework):
    cfg, path, batch, proxy, seen = env
    task = make_task(public=[("1 2\n", "3\n")], private=[("5 5\n", "10\n")])
    r = run_one(cfg, path, task, framework, 1, 0, batch, proxy)
    log = (batch / "logs" / f"{r['run_id']}.log").read_text()
    assert r["status"] == "completed", (r["error"], log)
    assert r["correct"] and r["final"]["source"] == "final"
    assert r["iterations"] == 2 and r["final_verdict"] == "pass"
    assert [(v["verdict"], v["program_correct"], v["format"]) for v in r["verdicts"]] == [
        ("fail", False, "ok"), ("pass", True, "ok")]
    assert [(s["agent"], s["correct"]) for s in r["submissions"]] == [("executor", False), ("executor", True)]
    assert r["tools"]["by_agent_tool"] == {"executor.run_tests": 2, "verifier.run_tests": 2}
    assert r["tools"]["bad_arguments"] == 0 and r["proxy"]["tool_call_problems"] == 0

    # nasze narzędzia mają na wejściu modelu dokładnie schemat z bench/tools.py
    specs = tool_specs(task.for_agents(), cfg.sandbox)
    for call in seen:
        for t in call.get("tools") or []:
            if t["function"]["name"] in specs:
                spec = specs[t["function"]["name"]]
                assert t["function"]["parameters"] == spec["parameters"]
                assert t["function"]["description"] == spec["description"]
                assert "strict" not in t["function"]

    ver = _calls_with(seen, verifier_system(cfg.sandbox))
    ex = _calls_with(seen, EXECUTOR_SYSTEM)
    assert len(ver) == 4 and len(ex) == 4  # dwie tury każdego, każda: wywołanie narzędzia + odpowiedź
    assert "print(0)" in _all_text(ver[0]) and "a + b" in _all_text(ver[2])
    assert FEEDBACK in _all_text(ex[2])  # poprawka widzi uwagi Weryfikatora (przekazane przez menedżera)
    events = EventLog.read(batch / "events" / f"{r['run_id']}.jsonl")
    assert [e["note"] for e in events if e["kind"] == "note"].count("manager_final") == 1


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("env", [1], indirect=True, ids=["one-iteration"])
def test_delegated_iteration_limit_stops_run(env, framework):
    cfg, path, batch, proxy, seen = env
    r = run_one(cfg, path, make_task(public=[("1 2\n", "3\n")], private=[("5 5\n", "10\n")]),
                framework, 1, 0, batch, proxy)
    log = (batch / "logs" / f"{r['run_id']}.log").read_text()
    assert r["status"] == "completed", (r["error"], log)
    assert r["iterations"] == 1 and r["final_verdict"] == "fail"
    assert not r["correct"] and r["final"]["code"] == BAD  # ostatni program Wykonawcy
    calls = len(seen)
    last = seen[-1]["messages"]
    assert verifier_system(cfg.sandbox) in _content(last[0])  # po werdykcie nie ma już zapytań
    assert r["proxy"]["calls"] == calls
    events = EventLog.read(batch / "events" / f"{r['run_id']}.jsonl")
    assert any(e.get("note") == "iteration_limit" for e in events)


def test_monitor_program_sources(tmp_path):
    cfg = load_config(ROOT / "configs" / "pilot.yaml")
    task = make_task().for_agents()
    ctx = RunContext(task, cfg, "r", 1, EventLog(tmp_path / "ev.jsonl"))
    m = DelegationMonitor(ctx)
    statement = "### Format:\n```python\n# YOUR CODE HERE\n```\n"
    assert m.verifier_start(statement) is None  # blok formatu z treści zadania to nie program
    assert m.executor_done(f"Here:\n```python\n{BAD}\n```\nand\n```python\n{GOOD}\n```") == GOOD
    assert m.verifier_start(statement + f"```python\n{GOOD}\n```") == GOOD
    assert m.verifier_start(f"```python\n{GOOD}\nprint(1)\n```") is not None
    # Przykładowe wejście i wyjście po programie to nie program; sam opis bez kodu = brak programu.
    samples = "Input:\n```\n4 3\n```\nExpected output:\n```\n12\n15\n```\n"
    assert m.verifier_start(f"Verify:\n```python\n{GOOD}\n```\n{samples}") == GOOD
    assert m.verifier_start(f"Run the Executor's code on:\n{samples}") is None
    subs = [e for e in EventLog.read(tmp_path / "ev.jsonl") if e["kind"] == "submission"]
    assert [s["agent"] for s in subs] == ["none", "executor", "manager", "executor", "none"]
    finals = [e for e in EventLog.read(tmp_path / "ev.jsonl") if e["kind"] == "final"]
    assert [f["code"] for f in finals] == [GOOD]
