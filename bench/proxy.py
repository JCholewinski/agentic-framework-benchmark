"""Proxy przed vLLM: jednolity pomiar tokenów i czasu oraz identyczny sampling we wszystkich frameworkach.

Framework w przebiegu `<run_id>` łączy się z  http://<host>:<proxy_port>/run/<run_id>/v1  (bez zmian
w kodzie frameworka: to zwykły base_url). Dla każdego zapytania /chat/completions proxy:
  - nadpisuje sampling wartościami z configu (sekcja `generation`), seed = seed przebiegu z runnera,
    pozostałe kary na wartości neutralne; co framework wysłał inaczej, zapisuje w `overridden`;
  - przy streamingu dopisuje stream_options.include_usage (żeby dostać liczbę tokenów);
  - pilnuje limits.max_llm_calls (po przekroczeniu zwraca błąd 400, a przebieg ma flagę call_limit);
  - zapisuje wiersz do <log_dir>/<run_id>.jsonl: tokeny (w tym z prefix cache), czas, finish_reason,
    wywołania narzędzi z kontrolą argumentów względem schematu, przekroczenie kontekstu (400 z vLLM).
Zamknięcie przebiegu (`close`) przerywa jego trwające zapytania: proxy zamyka połączenie z vLLM, a vLLM
przerywa generowanie. Inaczej po przekroczeniu limitu czasu model generowałby dalej i spowalniał kolejny przebieg.
Pozostałe ścieżki (np. /v1/models) przechodzą bez zmian.

Runner rejestruje przebieg przed startem i odbiera podsumowanie po końcu (`ProxyClient`):
    POST /admin/runs/<run_id> {"seed": 1}     GET /admin/runs/<run_id>     POST /admin/runs/<run_id>/close

Start na instancji (obok vLLM, np. w drugim oknie tmux):
    uv run python -m bench.proxy configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from bench.config import Config, load_config

RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
# Kary spoza configu ustawiamy na wartości neutralne (domyślne vLLM), żeby żaden framework ich nie zmienił.
NEUTRAL = {"frequency_penalty": 0.0, "repetition_penalty": 1.0, "min_p": 0.0, "n": 1}
DROP = ("max_completion_tokens",)  # zastępujemy jednym max_tokens z configu
OVERFLOW_MARK = "maximum context length"
UNPARSED_TOOL_MARKS = ("<tool_call>", "<function=")


def _error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status_code=status)


@dataclass
class RunState:
    run_id: str
    seed: int
    max_calls: int
    created_at: float
    closed: bool = False
    calls: int = 0
    rejected_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_chars: int = 0  # długość myślenia (pole reasoning), wliczonego w completion_tokens
    llm_time_s: float = 0.0
    http_errors: int = 0
    context_overflow: bool = False
    call_limit_hit: bool = False
    finish_length: int = 0  # odpowiedzi ucięte przez max_tokens
    tool_calls: int = 0
    tool_call_problems: int = 0
    unparsed_tool_calls: int = 0
    cancelled_calls: int = 0  # przerwane przy zamknięciu przebiegu (np. po przekroczeniu czasu)
    log_path: str = ""

    def summary(self) -> dict:
        return asdict(self)


@dataclass
class CallRecord:
    run_id: str
    call: int
    ts_start: float
    stream: bool
    model: str | None
    n_messages: int
    tool_names: list[str]
    overridden: dict
    latency_s: float = 0.0
    ttft_s: float | None = None
    status_code: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    finish_reason: str | None = None
    content_chars: int = 0
    reasoning_chars: int = 0
    tool_calls: list[dict] = field(default_factory=list)
    unparsed_tool_call: bool = False
    context_overflow: bool = False
    error: str | None = None
    request: dict | None = None
    response: dict | None = None


def apply_sampling(body: dict, cfg: Config, seed: int) -> dict:
    """Nadpisuje parametry samplingu w miejscu; zwraca {klucz: wartość wysłana przez framework}."""
    g = cfg.generation
    forced = {
        "temperature": g.temperature, "top_p": g.top_p, "top_k": g.top_k,
        "presence_penalty": g.presence_penalty, "max_tokens": g.max_tokens, "seed": seed, **NEUTRAL,
    }
    overridden = {}
    for key in DROP:
        if key in body:
            overridden[key] = body.pop(key)
    for key, value in forced.items():
        if key in body and body[key] != value:
            overridden[key] = body[key]
        body[key] = value
    return overridden


def check_tool_call(name: str | None, arguments: str | None, tools: dict[str, dict]) -> list[str]:
    """Problemy z wywołaniem narzędzia względem schematu z zapytania (pusta lista = poprawne)."""
    if name not in tools:
        return [f"unknown_tool:{name}"]
    try:
        args = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return ["invalid_json"]
    if not isinstance(args, dict):
        return ["arguments_not_object"]
    schema = tools[name] or {}
    props = schema.get("properties") or {}
    problems = [f"missing_required:{k}" for k in schema.get("required", []) if k not in args]
    if props:
        problems += [f"unknown_arg:{k}" for k in args if k not in props]
    return problems


def _tool_schemas(body: dict) -> dict[str, dict]:
    out = {}
    for t in body.get("tools") or []:
        fn = t.get("function") or {}
        if fn.get("name"):
            out[fn["name"]] = fn.get("parameters") or {}
    return out


class _StreamAccumulator:
    """Składa odpowiedź ze strumienia SSE (treść, wywołania narzędzi, usage), bez zmiany przesyłanych bajtów."""

    def __init__(self) -> None:
        self._buf = b""
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.tool_calls: dict[int, dict] = {}
        self.finish_reason: str | None = None
        self.usage: dict | None = None
        self.first_token_at: float | None = None

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                continue
            try:
                self._event(json.loads(payload))
            except (json.JSONDecodeError, AttributeError, TypeError):
                continue

    def _event(self, ev: dict) -> None:
        if ev.get("usage"):
            self.usage = ev["usage"]
        for ch in ev.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                self.content.append(delta["content"])
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                self.reasoning.append(reasoning)
            for tc in delta.get("tool_calls") or []:
                slot = self.tool_calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            if (delta.get("content") or delta.get("tool_calls") or reasoning) and self.first_token_at is None:
                self.first_token_at = time.monotonic()
            if ch.get("finish_reason"):
                self.finish_reason = ch["finish_reason"]

    def message(self) -> dict:
        calls = [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                 for _, c in sorted(self.tool_calls.items())]
        return {"role": "assistant", "content": "".join(self.content) or None,
                "reasoning_content": "".join(self.reasoning) or None, "tool_calls": calls or None}


class Proxy:
    def __init__(self, cfg: Config, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.cfg = cfg
        self.transport = transport
        self.runs: dict[str, RunState] = {}
        self.log_dir = Path(cfg.proxy.log_dir)
        self.client: httpx.AsyncClient | None = None
        self.inflight: dict[str, set[asyncio.Task]] = {}  # trwające zapytania (bez streamingu) do vLLM

    async def close(self, run_id: str) -> RunState:
        state = self.runs[run_id]
        state.closed = True
        tasks = self.inflight.pop(run_id, set())
        for task in tasks:
            task.cancel()  # streaming przerywa się sam: relay sprawdza state.closed przy każdym fragmencie
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.sleep(0.05)  # obsługa przerwanych zapytań zapisuje je do logu i podsumowania
        return state

    # --- przebiegi -----------------------------------------------------------------------------
    def register(self, run_id: str, seed: int, max_calls: int | None) -> RunState:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        state = RunState(run_id, seed, max_calls or self.cfg.limits.max_llm_calls, time.time(),
                         log_path=str(self.log_dir / f"{run_id}.jsonl"))
        self.runs[run_id] = state
        return state

    def _write(self, state: RunState, rec: CallRecord) -> None:
        with open(state.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    def _finish(self, state: RunState, rec: CallRecord, message: dict | None, usage: dict | None,
                tools: dict[str, dict], body: dict) -> None:
        if usage:
            rec.prompt_tokens = usage.get("prompt_tokens")
            rec.completion_tokens = usage.get("completion_tokens")
            rec.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if message:
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            rec.content_chars = len(content)
            rec.reasoning_chars = len(reasoning)
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function") or {}
                problems = check_tool_call(fn.get("name"), fn.get("arguments"), tools)
                rec.tool_calls.append({"name": fn.get("name"), "ok": not problems, "problems": problems})
            # Także wywołanie wpisane w myślenie: parser narzędzi vLLM go nie widzi, więc przepada.
            rec.unparsed_tool_call = not rec.tool_calls and any(m in content or m in reasoning
                                                                for m in UNPARSED_TOOL_MARKS)
        if self.cfg.proxy.log_bodies:
            rec.request = body
            rec.response = message
        state.prompt_tokens += rec.prompt_tokens or 0
        state.completion_tokens += rec.completion_tokens or 0
        state.cached_tokens += rec.cached_tokens or 0
        state.reasoning_chars += rec.reasoning_chars
        state.llm_time_s += rec.latency_s
        state.http_errors += rec.status_code >= 400
        state.context_overflow |= rec.context_overflow
        state.finish_length += rec.finish_reason == "length"
        state.tool_calls += len(rec.tool_calls)
        state.tool_call_problems += sum(not t["ok"] for t in rec.tool_calls)
        state.unparsed_tool_calls += rec.unparsed_tool_call
        state.cancelled_calls += rec.status_code == 499
        self._write(state, rec)

    # --- zapytania do modelu -------------------------------------------------------------------
    async def chat(self, run_id: str, request: Request) -> Response:
        state = self.runs.get(run_id)
        if state is None or state.closed:
            return _error(404, f"run {run_id!r} is not registered in the proxy (or already closed)", "unknown_run")
        try:
            body: dict[str, Any] = await request.json()
        except json.JSONDecodeError:
            return _error(400, "request body is not valid JSON", "invalid_request")
        if state.calls >= state.max_calls:
            state.rejected_calls += 1
            state.call_limit_hit = True
            return _error(400, f"LLM call limit for this run reached ({state.max_calls})", "llm_call_limit")
        state.calls += 1

        overridden = apply_sampling(body, self.cfg, state.seed)
        stream = bool(body.get("stream"))
        if stream:
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        tools = _tool_schemas(body)
        rec = CallRecord(run_id, state.calls, time.time(), stream, body.get("model"),
                         len(body.get("messages") or []), list(tools), overridden)
        t0 = time.monotonic()

        async def send() -> tuple[httpx.Response, bytes | None]:
            req = self.client.build_request("POST", "/v1/chat/completions", json=body)
            up = await self.client.send(req, stream=stream)
            if stream and up.status_code == 200:
                return up, None
            try:
                return up, await up.aread()
            finally:
                await up.aclose()

        inner = asyncio.create_task(send())
        bucket = self.inflight.setdefault(run_id, set())
        bucket.add(inner)
        try:
            upstream, raw = await inner
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                raise  # anulowano samo obsłużenie zapytania, nie przez close()
            rec.latency_s, rec.status_code, rec.error = time.monotonic() - t0, 499, "cancelled: run closed"
            self._finish(state, rec, None, None, tools, body)
            return _error(499, "run closed by the runner (time limit)", "run_closed")
        except httpx.HTTPError as e:
            rec.latency_s, rec.status_code, rec.error = time.monotonic() - t0, 502, f"upstream: {e!r}"
            self._finish(state, rec, None, None, tools, body)
            return _error(502, f"vLLM unreachable: {e!r}", "upstream_error")
        finally:
            bucket.discard(inner)

        if raw is not None:
            rec.latency_s, rec.status_code = time.monotonic() - t0, upstream.status_code
            message = usage = None
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                data = {}
            if upstream.status_code == 200:
                choice = (data.get("choices") or [{}])[0]
                message, usage = choice.get("message"), data.get("usage")
                rec.finish_reason = choice.get("finish_reason")
            else:
                rec.error = raw.decode("utf-8", errors="replace")[:2000]
                rec.context_overflow = upstream.status_code == 400 and OVERFLOW_MARK in rec.error
            self._finish(state, rec, message, usage, tools, body)
            return Response(raw, status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type", "application/json"))

        acc = _StreamAccumulator()

        async def relay():
            try:
                async for chunk in upstream.aiter_bytes():
                    if state.closed:
                        rec.status_code, rec.error = 499, "cancelled: run closed"
                        break
                    acc.feed(chunk)
                    yield chunk
            except httpx.HTTPError as e:
                rec.error = f"stream interrupted: {e!r}"
            finally:
                await upstream.aclose()
                acc.feed(b"\n")
                rec.latency_s, rec.status_code = time.monotonic() - t0, rec.status_code or 200
                rec.ttft_s = acc.first_token_at - t0 if acc.first_token_at else None
                rec.finish_reason = acc.finish_reason
                if acc.finish_reason is None and rec.error is None:
                    rec.error = "stream ended without finish_reason (client disconnected?)"
                self._finish(state, rec, acc.message(), acc.usage, tools, body)

        return StreamingResponse(relay(), status_code=200, media_type="text/event-stream")

    async def passthrough(self, path: str, request: Request) -> Response:
        try:
            upstream = await self.client.request(
                request.method, f"/v1/{path}", params=request.query_params, content=await request.body(),
                headers={"content-type": request.headers.get("content-type", "application/json")})
        except httpx.HTTPError as e:
            return _error(502, f"vLLM unreachable: {e!r}", "upstream_error")
        return Response(upstream.content, status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type"))


def create_app(cfg: Config, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    proxy = Proxy(cfg, transport)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        timeout = httpx.Timeout(cfg.proxy.upstream_timeout_s, connect=10.0)
        async with httpx.AsyncClient(base_url=f"http://{cfg.endpoints.host}:{cfg.vllm.port}", timeout=timeout,
                                     transport=transport) as client:
            proxy.client = client
            yield

    app = FastAPI(lifespan=lifespan)
    app.state.proxy = proxy

    @app.get("/health")
    async def health():
        return {"ok": True, "runs": len(proxy.runs)}

    @app.post("/admin/runs/{run_id}")
    async def register(run_id: str, request: Request):
        if not RUN_ID_RE.match(run_id):
            return _error(400, "run_id may contain only letters, digits, '.', '_' and '-'", "invalid_run_id")
        if run_id in proxy.runs:
            return _error(409, f"run {run_id!r} already registered", "duplicate_run")
        data = await request.json()
        state = proxy.register(run_id, int(data["seed"]), data.get("max_llm_calls"))
        return JSONResponse(state.summary(), status_code=201)

    @app.get("/admin/runs/{run_id}")
    async def summary(run_id: str):
        state = proxy.runs.get(run_id)
        return state.summary() if state else _error(404, f"unknown run {run_id!r}", "unknown_run")

    @app.post("/admin/runs/{run_id}/close")
    async def close(run_id: str):
        if run_id not in proxy.runs:
            return _error(404, f"unknown run {run_id!r}", "unknown_run")
        return (await proxy.close(run_id)).summary()

    @app.post("/run/{run_id}/v1/chat/completions")
    async def chat(run_id: str, request: Request):
        return await proxy.chat(run_id, request)

    @app.api_route("/run/{run_id}/v1/{path:path}", methods=["GET", "POST"])
    async def other(run_id: str, path: str, request: Request):
        return await proxy.passthrough(path, request)

    return app


class ProxyClient:
    """Synchroniczny klient części administracyjnej (dla runnera)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.http = httpx.Client(base_url=f"http://{cfg.endpoints.host}:{cfg.endpoints.proxy_port}", timeout=10.0)

    def _ok(self, r: httpx.Response) -> dict:
        r.raise_for_status()
        return r.json()

    def register(self, run_id: str, seed: int, max_llm_calls: int | None = None) -> dict:
        return self._ok(self.http.post(f"/admin/runs/{run_id}", json={"seed": seed, "max_llm_calls": max_llm_calls}))

    def summary(self, run_id: str) -> dict:
        return self._ok(self.http.get(f"/admin/runs/{run_id}"))

    def close(self, run_id: str) -> dict:
        return self._ok(self.http.post(f"/admin/runs/{run_id}/close"))


def main() -> None:
    import uvicorn

    p = argparse.ArgumentParser()
    p.add_argument("config")
    a = p.parse_args()
    cfg = load_config(a.config)
    print(f">> proxy :{cfg.endpoints.proxy_port} -> vLLM {cfg.vllm_base_url}, log: {cfg.proxy.log_dir}/<run_id>.jsonl")
    uvicorn.run(create_app(cfg), host=cfg.endpoints.host, port=cfg.endpoints.proxy_port, log_level="warning")


if __name__ == "__main__":
    main()
