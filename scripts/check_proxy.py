"""Test proxy i narzędzi z prawdziwym modelem (krok 4). Na instancji, gdy działają vLLM i proxy:

    uv run python scripts/check_proxy.py configs/pilot.yaml

Sprawdza:
  sampling   proxy nadpisuje temperaturę wysłaną przez klienta i zapisuje to w `overridden`
  usage      tokeny w zwykłej odpowiedzi i w streamingu; tokeny z prefix cache przy powtórzonym prompcie
  limit      po limits.max_llm_calls proxy odrzuca zapytanie (400, llm_call_limit)
  agent      mini-pętla: model rozwiązuje łatwe zadanie pilotażowe, wołając run_python / run_tests
Raport: results/checks/proxy_check_<data>.json (log zapytań: <proxy.log_dir>/<run_id>.jsonl)
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import openai
from openai import OpenAI

from bench.config import load_config
from bench.grader import grade
from bench.proxy import ProxyClient
from bench.tasks import load_tasks
from bench.tools import ToolLog, make_tools, tool_specs

SYSTEM = (
    "You solve competitive programming problems in Python. Use the tools to run and test your code. "
    "When the example tests pass, reply with the final program in a single ```python code block."
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("--task", default="abc388_b", help="zadanie do mini-pętli agenta")
    p.add_argument("--max-steps", type=int, default=8)
    a = p.parse_args()
    cfg = load_config(a.config)
    admin = ProxyClient(cfg)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report: dict = {"config": a.config, "time": stamp}

    def client(run_id: str) -> OpenAI:
        return OpenAI(base_url=cfg.proxy_base_url(run_id), api_key=cfg.endpoints.api_key, max_retries=0)

    # sampling + usage + prefix cache
    rid = f"check-{stamp}-basic"
    admin.register(rid, seed=1)
    c = client(rid)
    msgs = [{"role": "user", "content": "List three prime numbers. " + "Context: primes are fun. " * 300}]
    for _ in range(2):
        c.chat.completions.create(model=cfg.model.served_name, messages=msgs, temperature=0.0, max_tokens=50)
    stream = c.chat.completions.create(model=cfg.model.served_name, messages=msgs, stream=True)
    streamed = "".join(ch.choices[0].delta.content or "" for ch in stream if ch.choices)
    summary = admin.close(rid)
    recs = [json.loads(line) for line in Path(summary["log_path"]).read_text().splitlines()]
    report["basic"] = {
        "summary": summary,
        "overridden_first_call": recs[0]["overridden"],
        "cached_tokens_per_call": [r["cached_tokens"] for r in recs],
        "stream_usage": [recs[2]["prompt_tokens"], recs[2]["completion_tokens"]],
        "stream_text_chars": len(streamed),
        "ok": recs[0]["overridden"].get("temperature") == 0.0 and all(r["prompt_tokens"] for r in recs)
              and (recs[1]["cached_tokens"] or 0) > 0,
    }

    # limit zapytań
    rid = f"check-{stamp}-limit"
    admin.register(rid, seed=1, max_llm_calls=1)
    c = client(rid)
    c.chat.completions.create(model=cfg.model.served_name, messages=[{"role": "user", "content": "Hi"}], max_tokens=5)
    try:
        c.chat.completions.create(model=cfg.model.served_name, messages=[{"role": "user", "content": "Hi"}])
        limit_ok = False
    except openai.BadRequestError as e:
        limit_ok = "llm_call_limit" in str(e)
    report["limit"] = {"summary": admin.close(rid), "ok": limit_ok}

    # mini-pętla agenta z naszymi narzędziami
    (task,) = load_tasks(cfg, [a.task])
    view = task.for_agents()
    log = ToolLog()
    fns = {f.__name__: f for f in make_tools(view, cfg.sandbox, log, agent="check")}
    tools = [{"type": "function", "function": {"name": n, **s}} for n, s in tool_specs(view, cfg.sandbox).items()]
    rid = f"check-{stamp}-agent"
    admin.register(rid, seed=1)
    c = client(rid)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": view.statement}]
    final = None
    t0 = time.monotonic()
    for _ in range(a.max_steps):
        resp = c.chat.completions.create(model=cfg.model.served_name, messages=msgs, tools=tools)
        m = resp.choices[0].message
        msgs.append(m.model_dump(exclude_none=True))
        if not m.tool_calls:
            final = m.content or ""
            break
        for tc in m.tool_calls:
            out = fns[tc.function.name](**json.loads(tc.function.arguments))
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": out})
    code = final.split("```python", 1)[1].split("```", 1)[0] if final and "```python" in final else None
    g = grade(code, task, cfg.sandbox)
    report["agent"] = {
        "task": a.task, "steps": len([m for m in msgs if m["role"] == "assistant"]),
        "time_s": round(time.monotonic() - t0, 1), "tool_calls": log.to_list(), "proxy": admin.close(rid),
        "final_code": code, "grade": g.to_dict(), "ok": bool(log.records) and code is not None,
    }

    out = Path("results/checks") / f"proxy_check_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name in ("basic", "limit", "agent"):
        print(f"{name:8s} {'OK' if report[name]['ok'] else '!! PROBLEM'}")
    ag = report["agent"]
    print(f"agent: {ag['steps']} odpowiedzi modelu, {len(ag['tool_calls'])} wywołań narzędzi, {ag['time_s']} s, "
          f"ocena na ukrytych testach: {'pass' if g.passed else 'fail'}")
    print(f"prefix cache (tokeny z cache w kolejnych zapytaniach): {report['basic']['cached_tokens_per_call']}")
    print(f"raport: {out}")


if __name__ == "__main__":
    main()
