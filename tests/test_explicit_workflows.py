"""Jawne workflow przez runner, proxy i udawany model, który odgrywa role
po promptach systemowych: Wykonawca najpierw oddaje zły program, Weryfikator go odrzuca, poprawka przechodzi."""

import itertools
import json

import pytest
import yaml
from fastapi import FastAPI

from bench.config import load_config
from bench.prompts import EXECUTOR_SYSTEM, PLANNER_SYSTEM, verifier_system
from bench.proxy import ProxyClient, create_app
from bench.runner import run_one
from bench.tools import tool_specs
from tests.conftest import ROOT, make_task
from tests.test_runner import _free_port, _serve

GOOD = "a, b = map(int, input().split())\nprint(a + b)"
BAD = "print(0)"
_ids = itertools.count()


def _tool_call(name: str, args: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{next(_ids)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part["text"] for part in content if part["type"] == "text")
    return content or ""


def _repair_reply(msgs: list[dict]) -> dict:
    system, last = _content(msgs[0]), msgs[-1]
    users = " ".join(_content(m) for m in msgs if m["role"] == "user")
    if system.startswith("You are the Planner"):
        return {"role": "assistant", "content": "Read a and b, print their sum."}
    if system.startswith("You are the Executor"):
        code = GOOD if "Feedback from the Verifier" in users else BAD
        if len(msgs) == 2:
            return _tool_call("run_tests", {})
        if "must be the complete solution code" in _content(last):
            return _tool_call("run_tests", {"code": code, "unexpected": True})
        if last["role"] == "tool" and "unknown argument(s)" not in _content(last):
            return {"role": "assistant", "content": f"Done.\n```python\n{code}\n```"}
        return _tool_call("run_tests", {"code": code})
    if last["role"] == "tool":
        ok = "1/1 passed" in _content(last)
        verdict = {"verdict": "pass" if ok else "fail",
                   "feedback": "" if ok else "Wrong answer on example 1: prints 0 instead of the sum."}
        return {"role": "assistant", "content": json.dumps(verdict)}
    program = users.split("### Program from the Executor:\n```python\n", 1)[1].split("\n```", 1)[0]
    return _tool_call("run_tests", {"code": program})


def _incomplete_reply(msgs: list[dict]) -> dict:
    system = _content(msgs[0])
    if system.startswith("You are the Planner"):
        return {"role": "assistant", "content": "Read a and b, print their sum."}
    if system.startswith("You are the Executor"):
        return {"role": "assistant", "content": "I have no program."}
    return {"role": "assistant", "content": "I have no verdict."}


def _broken_json_reply(msgs: list[dict]) -> dict:
    """Wykonawca najpierw wysyła wywołanie narzędzia z argumentami, które nie są poprawnym JSON-em,
    potem nieznane narzędzie, potem dobry program; Weryfikator od razu daje pass."""
    system, last = _content(msgs[0]), msgs[-1]
    if system.startswith("You are the Planner"):
        return {"role": "assistant", "content": "Read a and b, print their sum."}
    if system.startswith("You are the Executor"):
        if len(msgs) == 2:
            return {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{next(_ids)}", "type": "function",
                "function": {"name": "run_tests", "arguments": '{"code": "print(1)"'}}]}
        if "not valid JSON" in _content(last):
            return _tool_call("compile", {"code": GOOD})
        return {"role": "assistant", "content": f"```python\n{GOOD}\n```"}
    return {"role": "assistant", "content": json.dumps({"verdict": "pass", "feedback": ""})}


def _flaky_model(seen: list) -> FastAPI:
    """Pierwsze zapytanie kończy się błędem 500: przy max_retries=0 klient go nie ponawia."""
    app = _scripted_model(seen, _repair_reply)

    @app.middleware("http")
    async def fail_first(request, call_next):
        if request.url.path == "/v1/chat/completions" and not getattr(app.state, "failed", False):
            app.state.failed = True
            from fastapi.responses import JSONResponse
            return JSONResponse({"error": {"message": "boom"}}, status_code=500)
        return await call_next(request)

    return app


def _scripted_model(seen: list, reply) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"data": [{"id": "qwen3.8-27b"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        seen.append(body)
        msg = reply(body["messages"])
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}

    return app


@pytest.fixture
def env(tmp_path, request):
    reply, max_iterations = getattr(request, "param", (_repair_reply, 3))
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
    model = _flaky_model(seen) if reply == "flaky" else _scripted_model(seen, reply)
    servers = [_serve(model, vllm_port), _serve(create_app(cfg), proxy_port)]
    yield cfg, str(cfg_path), tmp_path / "batch", ProxyClient(cfg), seen
    for s in servers:
        s.should_exit = True


@pytest.mark.parametrize("framework", ["langgraph_explicit", "maf_workflow"])
def test_explicit_workflow_repair_loop(env, framework):
    cfg, path, batch, proxy, seen = env
    task = make_task(public=[("1 2\n", "3\n")], private=[("5 5\n", "10\n")])
    r = run_one(cfg, path, task, framework, 1, 0, batch, proxy)
    log = (batch / "logs" / f"{r['run_id']}.log").read_text()
    assert r["status"] == "completed", (r["error"], log)
    assert r["correct"] and r["iterations"] == 2 and r["final_verdict"] == "pass"
    assert [(v["verdict"], v["program_correct"], v["format"]) for v in r["verdicts"]] == [
        ("fail", False, "ok"), ("pass", True, "ok")]
    assert r["tools"]["by_agent_tool"] == {"executor.run_tests": 4, "verifier.run_tests": 2}
    assert r["tools"]["bad_arguments"] == 2 and r["tools"]["tool_exceptions"] == 0
    proxy_summary = r["proxy"]
    assert proxy_summary["calls"] == 11 and proxy_summary["tool_call_problems"] == 2
    assert proxy_summary["prompt_tokens"] == 1100 and proxy_summary["completion_tokens"] == 110
    assert _content(seen[0]["messages"][0]) == PLANNER_SYSTEM
    assert not seen[0].get("tools")

    specs = tool_specs(task.for_agents(), cfg.sandbox)
    for call in seen[1:]:
        functions = {t["function"]["name"]: t["function"] for t in call["tools"]}
        assert functions.keys() == specs.keys()
        for name, spec in specs.items():
            assert functions[name]["description"] == spec["description"]
            assert functions[name]["parameters"] == spec["parameters"]

    ver_system = verifier_system(cfg.sandbox)
    ver = [b["messages"] for b in seen if _content(b["messages"][0]) == ver_system]
    assert [len(m) for m in ver] == [2, 4, 2, 4]  # każda iteracja to nowa rozmowa Weryfikatora
    assert "print(0)" in _content(ver[0][1]) and "a + b" in _content(ver[2][1])
    ex = [b["messages"] for b in seen if _content(b["messages"][0]) == EXECUTOR_SYSTEM]
    assert [len(m) for m in ex] == [2, 4, 6, 8, 10, 12]
    assert "Read a and b, print their sum." in _content(ex[0][1])
    assert "must be the complete solution code" in _content(ex[1][-1])
    assert "unknown argument(s) unexpected" in _content(ex[2][-1])
    assert "Feedback from the Verifier" in _content(ex[4][-1])  # poprawka w tej samej rozmowie
    assert "Wrong answer on example 1" in _content(ex[4][-1])


@pytest.mark.parametrize("framework", ["langgraph_explicit", "maf_workflow"])
@pytest.mark.parametrize("env", [(_incomplete_reply, 2)], indirect=True, ids=["two-iterations"])
def test_explicit_workflow_limits_invalid_verdicts(env, framework):
    cfg, path, batch, proxy, seen = env
    r = run_one(cfg, path, make_task(), framework, 1, 0, batch, proxy)
    log = (batch / "logs" / f"{r['run_id']}.log").read_text()
    assert r["status"] == "completed", (r["error"], log)
    assert not r["correct"] and r["final"]["grade"]["first_failure"] == "no_code"
    assert r["iterations"] == 2 and r["proxy"]["calls"] == 5
    assert r["counts"]["submissions_without_code"] == 2
    assert [v["format"] for v in r["verdicts"]] == ["invalid", "invalid"]
    ver_system = verifier_system(cfg.sandbox)
    verifier_calls = [call["messages"] for call in seen if _content(call["messages"][0]) == ver_system]
    assert len(verifier_calls) == 2
    assert all("```python\n\n```" in _content(msgs[-1]) for msgs in verifier_calls)


@pytest.mark.parametrize("framework", ["langgraph_explicit", "maf_workflow"])
@pytest.mark.parametrize("env", [(_broken_json_reply, 3)], indirect=True, ids=["broken-json"])
def test_explicit_workflow_bad_tool_calls(env, framework):
    """Zepsuty JSON argumentów trafia do wspólnego narzędzia (ten sam komunikat w obu frameworkach),
    nieznane narzędzie dostaje komunikat frameworka; proxy liczy oba problemy jednakowo."""
    cfg, path, batch, proxy, seen = env
    r = run_one(cfg, path, make_task(public=[("1 2\n", "3\n")], private=[("5 5\n", "10\n")]),
                framework, 1, 0, batch, proxy)
    log = (batch / "logs" / f"{r['run_id']}.log").read_text()
    assert r["status"] == "completed", (r["error"], log)
    assert r["correct"] and r["iterations"] == 1
    assert r["tools"]["bad_arguments"] == 1 and r["tools"]["tool_exceptions"] == 0
    assert r["proxy"]["tool_call_problems"] == 2
    ex = [b["messages"] for b in seen if _content(b["messages"][0]) == EXECUTOR_SYSTEM]
    assert [len(m) for m in ex] == [2, 4, 6]
    assert ex[1][-1]["role"] == "tool"
    assert _content(ex[1][-1]) == ("Error: the arguments of run_tests are not valid JSON; "
                                   "send a JSON object with the arguments.")
    assert ex[2][-1]["role"] == "tool" and "compile" in _content(ex[2][-1])


@pytest.mark.parametrize("framework", ["langgraph_explicit", "maf_workflow"])
@pytest.mark.parametrize("env", [("flaky", 3)], indirect=True, ids=["no-retries"])
def test_explicit_workflow_no_retries(env, framework):
    cfg, path, batch, proxy, seen = env
    r = run_one(cfg, path, make_task(), framework, 1, 0, batch, proxy)
    assert r["status"] != "completed"
    assert r["proxy"]["calls"] == 1 and not seen  # błąd 500 nie został ponowiony
