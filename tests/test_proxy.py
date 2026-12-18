import json

import httpx
from fastapi.testclient import TestClient

from bench.proxy import apply_sampling, check_tool_call, create_app

TOOLS = [{"type": "function", "function": {"name": "run_python", "parameters": {
    "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}}]


class FakeVllm:
    """Udaje vLLM: zapamiętuje zapytania, odpowiada wywołaniem narzędzia albo błędem kontekstu."""

    def __init__(self):
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-27b"}]})
        body = json.loads(request.content)
        self.requests.append(body)
        if body["messages"][0]["content"] == "too long":
            return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 65536 tokens"}})
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 64}}
        if body["messages"][0]["content"] == "think":  # myślenie z wywołaniem narzędzia wpisanym w reasoning
            reasoning = "Let me test it. <tool_call><function=run_python>"
            if not body.get("stream"):
                return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "",
                                      "reasoning": reasoning}, "finish_reason": "stop"}], "usage": usage})
            events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "reasoning": reasoning[:9]}}]},
                      {"choices": [{"index": 0, "delta": {"reasoning": reasoning[9:]}}]},
                      {"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": usage}]
            sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        call = {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": '{"code": "print(1)"}'}}
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": None,
                                  "tool_calls": [call]}, "finish_reason": "tool_calls"}], "usage": usage})
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi "}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {
                "name": "run_python", "arguments": '{"co'}}]}}]},
            {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'de": 1, "x": 2}'}}]},
                          "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": usage},
        ]
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})


def chat(client, run_id, content="hi", **extra):
    body = {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": content}], "tools": TOOLS, **extra}
    return client.post(f"/run/{run_id}/v1/chat/completions", json=body)


def records(cfg, run_id):
    return [json.loads(line) for line in open(f"{cfg.proxy.log_dir}/{run_id}.jsonl")]


def test_apply_sampling(cfg):
    body = {"temperature": 0.0, "max_completion_tokens": 10, "top_p": cfg.generation.top_p}
    overridden = apply_sampling(body, cfg, seed=7)
    assert overridden == {"temperature": 0.0, "max_completion_tokens": 10}
    assert body["temperature"] == cfg.generation.temperature and body["seed"] == 7
    assert body["top_k"] == cfg.generation.top_k and "max_completion_tokens" not in body


def test_check_tool_call():
    schemas = {"run_python": TOOLS[0]["function"]["parameters"]}
    assert check_tool_call("run_python", '{"code": "x"}', schemas) == []
    assert check_tool_call("run_pyton", "{}", schemas) == ["unknown_tool:run_pyton"]
    assert check_tool_call("run_python", '{"code": ', schemas) == ["invalid_json"]
    assert check_tool_call("run_python", '{"src": "x"}', schemas) == ["missing_required:code", "unknown_arg:src"]


def test_proxy_end_to_end(cfg):
    fake = FakeVllm()
    with TestClient(create_app(cfg, transport=httpx.MockTransport(fake))) as client:
        assert chat(client, "r1").status_code == 404  # nierejestrowany przebieg
        assert client.post("/admin/runs/r1", json={"seed": 11, "max_llm_calls": 3}).status_code == 201
        assert client.post("/admin/runs/r1", json={"seed": 11}).status_code == 409

        r = chat(client, "r1", temperature=0.0)
        assert r.status_code == 200 and r.json()["choices"][0]["finish_reason"] == "tool_calls"
        assert fake.requests[-1]["seed"] == 11 and fake.requests[-1]["temperature"] == cfg.generation.temperature

        r = chat(client, "r1", stream=True)
        assert r.status_code == 200 and "data: [DONE]" in r.text  # strumień przechodzi bez zmian
        assert fake.requests[-1]["stream_options"] == {"include_usage": True}

        assert chat(client, "r1", content="too long").status_code == 400
        limited = chat(client, "r1")
        assert limited.status_code == 400 and limited.json()["error"]["type"] == "llm_call_limit"
        assert client.get("/run/r1/v1/models").json()["data"][0]["id"] == "qwen3.8-27b"

        s = client.post("/admin/runs/r1/close").json()
        assert chat(client, "r1").status_code == 404

    assert s["calls"] == 3 and s["rejected_calls"] == 1 and s["call_limit_hit"]
    assert s["prompt_tokens"] == 200 and s["completion_tokens"] == 40 and s["cached_tokens"] == 128
    assert s["context_overflow"] and s["http_errors"] == 1
    assert s["tool_calls"] == 2 and s["tool_call_problems"] == 1  # w strumieniu argument "x" spoza schematu

    recs = records(cfg, "r1")
    assert [r["call"] for r in recs] == [1, 2, 3]
    assert recs[0]["overridden"] == {"temperature": 0.0} and recs[0]["tool_calls"][0]["ok"]
    assert recs[1]["stream"] and recs[1]["response"]["content"] == "Hi "
    assert recs[1]["tool_calls"][0]["problems"] == ["unknown_arg:x"]
    assert recs[1]["ttft_s"] is not None and recs[1]["finish_reason"] == "tool_calls"
    assert recs[2]["context_overflow"] and recs[2]["status_code"] == 400


def test_proxy_records_reasoning(cfg):
    # Myślenie (pole reasoning) liczone osobno; wywołanie narzędzia wpisane w myślenie = nierozpoznane.
    with TestClient(create_app(cfg, transport=httpx.MockTransport(FakeVllm()))) as client:
        client.post("/admin/runs/r2", json={"seed": 1})
        assert chat(client, "r2", content="think").status_code == 200
        assert chat(client, "r2", content="think", stream=True).status_code == 200
        s = client.post("/admin/runs/r2/close").json()
    recs = records(cfg, "r2")
    n = len("Let me test it. <tool_call><function=run_python>")
    assert [r["reasoning_chars"] for r in recs] == [n, n] and s["reasoning_chars"] == 2 * n
    assert [r["unparsed_tool_call"] for r in recs] == [True, True] and s["unparsed_tool_calls"] == 2
    assert recs[1]["response"]["content"] == "Done." and recs[1]["content_chars"] == 5


def test_close_cancels_inflight_request(cfg):
    """Zamknięcie przebiegu (np. po limicie czasu) przerywa trwające zapytanie do vLLM."""
    import asyncio
    import threading
    import time

    started = threading.Event()

    async def slow_vllm(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.sleep(30)
        return httpx.Response(200, json={})

    with TestClient(create_app(cfg, transport=httpx.MockTransport(slow_vllm))) as client:
        client.post("/admin/runs/slow", json={"seed": 1})
        result = {}
        t = threading.Thread(target=lambda: result.update(r=chat(client, "slow")))
        t0 = time.monotonic()
        t.start()
        assert started.wait(5)
        s = client.post("/admin/runs/slow/close").json()
        t.join(10)
        assert not t.is_alive() and time.monotonic() - t0 < 10
    assert result["r"].status_code == 499 and result["r"].json()["error"]["type"] == "run_closed"
    assert s["calls"] == 1 and s["cancelled_calls"] == 1
    rec = records(cfg, "slow")[0]
    assert rec["status_code"] == 499 and rec["error"] == "cancelled: run closed"
