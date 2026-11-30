"""Udawana konfiguracja do testów runnera (zachowanie wybiera zmienna środowiskowa FAKE_MODE)."""

import os
import time

from openai import OpenAI

GOOD = "a, b = map(int, input().split())\nprint(a + b)\n"
BAD = "print(0)\n"


def run(ctx) -> None:
    mode = os.environ.get("FAKE_MODE", "good")
    client = OpenAI(base_url=ctx.base_url, api_key=ctx.api_key, max_retries=0)

    def ask(text: str) -> str:
        r = client.chat.completions.create(model=ctx.model, messages=[{"role": "user", "content": text}])
        return r.choices[0].message.content or ""

    if mode == "good":
        ask("plan")
        run_tests = {f.__name__: f for f in ctx.tools("executor")}["run_tests"]
        run_tests(code=BAD)
        ctx.submission(f"First try:\n```python\n{BAD}```")
        ctx.verdict('{"verdict": "pass", "feedback": "looks fine"}')  # błędny werdykt: program jest zły
        ctx.submission(f"```python\n{GOOD}```")
        ctx.verdict('```json\n{"verdict": "pass", "feedback": "ok\\n```python\\nprint(1)\\n```"}\n```')
    elif mode == "sleep":
        ctx.submission(f"```python\n{GOOD}```")
        time.sleep(60)
    elif mode == "raise":
        raise RuntimeError("framework exploded")
    elif mode == "limit":
        for _ in range(10):
            ask("again")
