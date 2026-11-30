"""Runner z udawanym frameworkiem (tests/fake_framework.py), prawdziwym proxy i udawanym vLLM (HTTP)."""

import json
import socket
import threading
import time

import pytest
import uvicorn
import yaml
from fastapi import FastAPI

from bench.config import load_config
from bench.proxy import ProxyClient, create_app
from bench.runner import run_one
from tests.conftest import ROOT, make_task

FAKE = "tests.fake_framework"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _serve(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.05)
    raise RuntimeError("server did not start")


def _fake_vllm() -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"data": [{"id": "qwen3.8-27b"}]}

    @app.get("/metrics")
    def metrics():
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse('vllm:num_requests_running{model_name="qwen3.8-27b"} 0.0\n')

    @app.post("/v1/chat/completions")
    def chat(body: dict):
        return {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}

    return app


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("runner")
    base = load_config(ROOT / "configs" / "pilot.yaml").model_dump()
    vllm_port, proxy_port = _free_port(), _free_port()
    base["vllm"]["port"] = vllm_port
    base["endpoints"]["proxy_port"] = proxy_port
    base["proxy"]["log_dir"] = str(tmp / "proxy")
    base["limits"].update(run_timeout_s=4, max_llm_calls=3)
    base["output"]["results_dir"] = str(tmp / "results")
    cfg_path = tmp / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(base))
    cfg = load_config(cfg_path)
    servers = [_serve(_fake_vllm(), vllm_port), _serve(create_app(cfg), proxy_port)]
    yield cfg, str(cfg_path), tmp / "batch", ProxyClient(cfg)
    for s in servers:
        s.should_exit = True


def _task():
    return make_task(public=[("1 2\n", "3\n")], private=[("5 5\n", "10\n"), ("0 0\n", "0\n")])


def test_completed_run_metrics(env, monkeypatch):
    cfg, path, batch, proxy = env
    monkeypatch.setenv("FAKE_MODE", "good")
    r = run_one(cfg, path, _task(), FAKE, 1, 7, batch, proxy)
    assert r["status"] == "completed" and r["error"] is None
    assert r["correct"] and r["final"]["source"] == "last_submission" and r["final"]["grade"]["n_tests"] == 3
    assert r["iterations"] == 2 and r["final_verdict"] == "pass"
    # macierz trafności: pierwszy werdykt `pass` dla złego programu, drugi dla dobrego
    assert [(v["verdict"], v["program_correct"]) for v in r["verdicts"]] == [("pass", False), ("pass", True)]
    assert [v["format"] for v in r["verdicts"]] == ["ok", "repaired"]
    assert r["counts"] == {"submissions_without_code": 0, "json_format_errors": 1, "invalid_verdicts": 0,
                           "role_violations": 1}
    assert r["tools"]["by_agent_tool"] == {"executor.run_tests": 1} and r["tools"]["calls"] == 1
    assert r["proxy"]["calls"] == 1 and r["proxy"]["prompt_tokens"] == 10 and r["seed"] == 7
    assert r["wall_time_s"] is not None and r["wall_time_s"] < 4
    events = [json.loads(line) for line in (batch / "events" / f"{r['run_id']}.jsonl").read_text().splitlines()]
    assert events[0]["kind"] == "start" and events[-1]["kind"] == "end"
    # proces frameworka nie dostał ukrytych testów
    spec = json.loads((batch / "specs" / f"{r['run_id']}.json").read_text())
    assert "private_tests" not in spec["task"]


def test_timeout_kills_run(env, monkeypatch):
    cfg, path, batch, proxy = env
    monkeypatch.setenv("FAKE_MODE", "sleep")
    t0 = time.monotonic()
    r = run_one(cfg, path, _task(), FAKE, 1, 0, batch, proxy)
    assert r["status"] == "timeout" and time.monotonic() - t0 < 30
    assert 3.5 < r["wall_time_s"] < 8
    assert r["correct"]  # program zgłoszony przed limitem czasu jest oceniany
    assert r["iterations"] == 0 and r["final_verdict"] is None


def test_exception_and_call_limit(env, monkeypatch):
    cfg, path, batch, proxy = env
    monkeypatch.setenv("FAKE_MODE", "raise")
    r = run_one(cfg, path, _task(), FAKE, 1, 0, batch, proxy)
    assert r["status"] == "framework_error" and "framework exploded" in r["error"]
    assert not r["correct"] and r["final"]["grade"]["first_failure"] == "no_code"

    monkeypatch.setenv("FAKE_MODE", "limit")
    r = run_one(cfg, path, _task(), FAKE, 1, 0, batch, proxy)
    assert r["status"] == "llm_call_limit" and r["proxy"]["call_limit_hit"] and r["proxy"]["calls"] == 3
