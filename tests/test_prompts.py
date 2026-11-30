from bench.parsing import extract_code, parse_verdict
from bench.prompts import executor_message, task_prompt, verifier_message, verifier_system
from bench.tools import tool_specs
from tests.conftest import make_task


def test_task_prompt_matches_livecodebench_layout():
    stdin = task_prompt(make_task())
    assert stdin.startswith("### Question:\n...\n\n### Format: Read the inputs from stdin")
    assert "```python\n# YOUR CODE HERE\n```" in stdin
    assert stdin.endswith("### Answer: (use the provided format with backticks)\n\n")
    t = make_task("functional", func_name="f").model_copy(update={"starter_code": "class Solution:\n    def f(self):"})
    func = task_prompt(t)
    assert "### Format: You will use the following starter code" in func
    assert "```python\nclass Solution:\n    def f(self):\n```" in func


def test_messages_and_system(cfg):
    t = make_task()
    assert "### Plan from the Planner:\nplan" in executor_message(t, " plan \n")
    assert "### Program from the Executor:\n```python\nprint(1)\n```" in verifier_message(t, "print(1)\n")
    vs = verifier_system(cfg.sandbox)
    assert "time limit of 6 s" in vs and '{"verdict": "pass" or "fail"' in vs
    # prompty wymieniają tylko narzędzia, które naprawdę istnieją
    assert set(tool_specs(t, cfg.sandbox)) == {"run_python", "run_tests"}


def test_extract_code():
    assert extract_code("Here:\n```python\nprint(1)\n```\ndone") == "print(1)"
    assert extract_code("```python\na=1\n```\nfixed:\n```python\nprint(2)\n```") == "print(2)"
    assert extract_code("no code") is None
    assert extract_code("```python\n\n```") is None
    assert extract_code(None) is None


def test_parse_verdict_formats():
    ok = parse_verdict('{"verdict": "pass", "feedback": "all good"}')
    assert (ok.verdict, ok.format, ok.has_code) == ("pass", "ok", False)

    fenced = parse_verdict('Result:\n```json\n{"verdict": "FAIL", "feedback": "crash on n=1"}\n```')
    assert (fenced.verdict, fenced.format, fenced.feedback) == ("fail", "repaired", "crash on n=1")

    no_fb = parse_verdict('{"verdict": "pass"}')
    assert (no_fb.verdict, no_fb.format, no_fb.feedback) == ("pass", "repaired", "")

    bad = parse_verdict("The program looks correct. PASS")
    assert (bad.verdict, bad.format, bad.passed) == (None, "invalid", False)
    assert parse_verdict(None).format == "invalid"
    assert parse_verdict('{"verdict": "maybe", "feedback": ""}').format == "invalid"


def test_verdict_with_code_is_flagged():
    v = parse_verdict('{"verdict": "fail", "feedback": "Use this:\\n```python\\nprint(2)\\n```"}')
    assert v.verdict == "fail" and v.has_code
    v = parse_verdict('{"verdict": "fail", "feedback": "Wrong.\\ndef solve():\\n    return 2"}')
    assert v.has_code
    assert not parse_verdict('{"verdict": "fail", "feedback": "solve() is O(n^2) for n = 2*10^5"}').has_code
