"""LangGraph (frameworks/langgraph_explicit.py) przez runner, proxy i udawany model, który odgrywa role
po promptach systemowych: Wykonawca najpierw oddaje zły program, Weryfikator go odrzuca, poprawka przechodzi."""

import itertools
import json

import pytest
import yaml
from fastapi import FastAPI

from bench.config import load_config
from bench.proxy import ProxyClient, create_app
from bench.runner import run_one
from tests.conftest import ROOT, make_task
from tests.test_runner import _free_port, _serve

GOOD = "a, b = map(int, input().split())\nprint(a + b)"
BAD = "print(0)"
_ids = itertools.count()


def _tool_call(name: str, args: dict) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{next(_ids)}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _scripted_model(seen: list) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"data": [{"id": "qwen3.8-27b"}]}

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        msgs = body["messages"]
        seen.append(body)
        system, last = msgs[0]["content"], msgs[-1]
        users = " ".join(m["content"] for m in msgs if m["role"] == "user")
        if system.startswith("You are the Planner"):
            msg = {"role": "assistant", "content": "Read a and b, print their sum."}
        elif system.startswith("You are the Executor"):
            code = GOOD if "Feedback from the Verifier" in users else BAD
            if last["role"] == "tool":
                msg = {"role": "assistant", "content": f"Done.\n```python\n{code}\n```"}
            else:
                msg = _tool_call("run_tests", {"code": code})
        else:  # Verifier
            if last["role"] == "tool":
                ok = "passed" in last["content"] and "1/1 passed" in last["content"]
                verdict = {"verdict": "pass" if ok else "fail",
                           "feedback": "" if ok else "Wrong answer on example 1: prints 0 instead of the sum."}
                msg = {"role": "assistant", "content": json.dumps(verdict)}
            else:
                program = users.split("### Program from the Executor:\n```python\n", 1)[1].split("\n```", 1)[0]
                msg = _tool_call("run_tests", {"code": program})
        finish = "tool_calls" if msg.get("tool_calls") else "stop"
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}

    return app


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("langgraph")
    base = load_config(ROOT / "configs" / "pilot.yaml").model_dump()
    vllm_port, proxy_port = _free_port(), _free_port()
    base["vllm"]["port"] = vllm_port
    base["endpoints"]["proxy_port"] = proxy_port
    base["proxy"]["log_dir"] = str(tmp / "proxy")
    base["output"]["results_dir"] = str(tmp / "results")
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    cfg = load_config(cfg_path)
    seen: list = []
    servers = [_serve(_scripted_model(seen), vllm_port), _serve(create_app(cfg), proxy_port)]
    yield cfg, str(cfg_path), tmp / "batch", ProxyClient(cfg), seen
    for s in servers:
        s.should_exit = True


def test_langgraph_repair_loop(env):
    cfg, path, batch, proxy, seen = env
    task = make_task(public=[("1 2\n", "3\n")], private=[("5 5\n", "10\n")])
    r = run_one(cfg, path, task, "langgraph_explicit", 1, 0, batch, proxy)
    log = (batch / "logs" / f"{r['run_id']}.log").read_text()
    assert r["status"] == "completed", (r["error"], log)
    assert r["correct"] and r["iterations"] == 2 and r["final_verdict"] == "pass"
    assert [(v["verdict"], v["program_correct"], v["format"]) for v in r["verdicts"]] == [
        ("fail", False, "ok"), ("pass", True, "ok")]
    assert r["tools"]["by_agent_tool"] == {"executor.run_tests": 2, "verifier.run_tests": 2}
    assert r["proxy"]["calls"] == 9 and r["proxy"]["tool_call_problems"] == 0
    # role dostają nasze prompty i schematy narzędzi
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in seen[1]["tools"]}
    assert tools["run_python"]["required"] == ["code"] and set(tools) == {"run_python", "run_tests"}
    assert "tools" not in seen[0]  # Koordynator bez narzędzi
    ver = [b["messages"] for b in seen if b["messages"][0]["content"].startswith("You are the Verifier")]
    assert [len(m) for m in ver] == [2, 4, 2, 4]  # każda iteracja to nowa rozmowa Weryfikatora
    assert "print(0)" in ver[0][1]["content"] and "a + b" in ver[2][1]["content"]
    ex = [b["messages"] for b in seen if b["messages"][0]["content"].startswith("You are the Executor")]
    assert len(ex[2]) == 6 and "Feedback from the Verifier" in ex[2][-1]["content"]  # poprawka w tej samej rozmowie
    assert "Wrong answer on example 1" in ex[2][-1]["content"]
