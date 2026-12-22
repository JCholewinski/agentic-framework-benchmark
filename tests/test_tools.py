import inspect
import typing

from bench.tools import ToolLog, make_tools, tool_specs
from tests.conftest import make_task

TASK = make_task("stdin", public=[("3\n", "6\n"), ("5\n", "10\n")], private=[("7\n", "14\n")])


def tools(cfg, task=TASK):
    log = ToolLog()
    run_python, run_tests = make_tools(task.for_agents(), cfg.sandbox, log, agent="executor")
    return run_python, run_tests, log


def test_signatures_match_specs(cfg):
    run_python, run_tests, _ = tools(cfg)
    specs = tool_specs(TASK.for_agents(), cfg.sandbox)
    for fn in (run_python, run_tests):
        assert fn.__doc__ == specs[fn.__name__]["description"]
        assert set(inspect.signature(fn).parameters) == set(specs[fn.__name__]["parameters"]["properties"])


def test_run_python_stdin_and_generator(cfg):
    run_python, _, log = tools(cfg)
    out = run_python("print(sum(map(int, input().split())))", stdin="1 2 3")
    assert "status: ok" in out and "6" in out
    out = run_python("n = int(input())\nprint(len(input().split()) == n)",
                     stdin_generator="n = 200000\nprint(n)\nprint(*range(n))")
    assert "input generator: ok" in out and "True" in out and "199999" not in out
    out = run_python("print(1)", stdin_generator="raise ValueError('boom')")
    assert "generator failed" in out and "ValueError" in out
    assert [r.tool for r in log.records] == ["run_python"] * 3 and log.records[0].agent == "executor"


def test_run_python_bad_args_and_truncation(cfg):
    run_python, _, log = tools(cfg)
    assert run_python("").startswith("Error")
    assert log.records[-1].status == "bad_arguments"
    assert run_python().startswith("Error")  # brak `code` (np. framework przekazał puste argumenty)
    out = run_python(code="print(1)", src="x")
    assert out.startswith("Error: unknown argument(s) src") and log.records[-1].detail == {"unexpected": ["src"]}
    sig = inspect.signature(run_python).parameters
    assert sig["code"].default is inspect.Parameter.empty and "unexpected" not in sig
    assert typing.get_type_hints(run_python)["code"] is str
    out = run_python("print('a' * 100000)")
    assert "characters omitted" in out and len(out) < 6000


def test_run_tests_uses_only_public(cfg):
    _, run_tests, log = tools(cfg)
    out = run_tests("print(int(input()) * 2)")
    assert out.startswith("Example tests: 2/2 passed")
    out = run_tests("n = int(input())\nprint(6)")
    assert "1/2 passed" in out and "expected output: 10" in out and "your output: 6" in out
    assert log.records[-1].detail["verdicts"] == ["pass", "wrong_answer"]
    assert "14" not in out  # ukryty test nie wycieka


def test_run_tests_functional(cfg):
    task = make_task("functional", func_name="add", public=[("1\n2", "3")])
    _, run_tests, _ = tools(cfg, task)
    ok = run_tests("class Solution:\n    def add(self, a: int, b: int) -> int:\n        return a + b")
    assert "1/1 passed" in ok
    bad = run_tests("class Solution:\n    def add(self, a, b):\n        return a - b")
    assert "your output: -1" in bad


def test_tool_budget_per_turn(cfg, tmp_path):
    # Ponad limit tury narzędzie nie uruchamia kodu; licznik agenta zeruje się na końcu jego tury.
    from bench.context import EventLog, RunContext

    ctx = RunContext(TASK.for_agents(), cfg, "r", 1, EventLog(tmp_path / "ev.jsonl"))
    limit = cfg.limits.max_tool_calls_per_turn
    run_python, run_tests = ctx.tools("executor")
    (verify_python, _) = ctx.tools("verifier")
    for _ in range(limit):
        assert "status: ok" in run_python("print(1)")
    blocked = run_tests("print(int(input()) * 2)")
    assert "tool call limit reached" in blocked and "Example tests" not in blocked
    assert "status: ok" in verify_python("print(1)")  # osobny licznik dla każdego agenta
    ctx.submission(code="print(1)")  # koniec tury Wykonawcy
    assert "status: ok" in run_python("print(1)")
    for _ in range(limit - 1):  # jedno wywołanie Weryfikatora już było
        assert "status: ok" in verify_python("print(1)")
    assert "tool call limit reached" in verify_python("print(1)")
    ctx.verdict('{"verdict": "fail", "feedback": "x"}')  # koniec tury Weryfikatora
    assert "status: ok" in verify_python("print(1)")
    statuses = [r.status for r in ctx.tool_log.records]
    assert statuses.count("call_limit") == 2
