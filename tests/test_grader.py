from bench.grader import compare_stdout, grade, run_tests
from bench.sandbox import execute
from tests.conftest import make_task

DOUBLE = make_task("stdin", public=[("3\n", "6\n")], private=[("10\n", "20\n"), ("0\n", "0\n")])
TWO_SUM = make_task("functional", func_name="twoSum",
                    public=[("[2, 7, 11, 15]\n9", "[0, 1]")], private=[("[3, 3]\n6", "[0, 1]")])


def test_compare_stdout_like_livecodebench():
    assert compare_stdout("6\n", "6")[0]
    assert compare_stdout("  1 2  \n3\n\n", "1 2\n3")[0]
    assert compare_stdout("0.50", "0.5")[0]  # liczby porównywane jako Decimal
    assert not compare_stdout("1 2", "1 3")[0]
    assert not compare_stdout("1\n2", "1")[0]
    assert not compare_stdout("Yes", "YES")[0]


def test_stdin_correct_and_wrong(cfg):
    assert grade("print(int(input()) * 2)", DOUBLE, cfg.sandbox).passed
    r = grade("n = int(input())\nprint(n * 2 if n < 5 else 0)", DOUBLE, cfg.sandbox)
    assert not r.passed and r.n_passed == 1 and r.first_failure.verdict == "wrong_answer"


def test_stdin_errors(cfg):
    assert grade("", DOUBLE, cfg.sandbox).first_failure.verdict == "no_code"
    assert grade("print(1/0)", DOUBLE, cfg.sandbox).first_failure.verdict == "runtime_error"
    assert grade("def f(:\n  pass", DOUBLE, cfg.sandbox).first_failure.verdict == "runtime_error"
    fast = cfg.sandbox.model_copy(update={"test_timeout_s": 1})
    assert grade("while True: pass", DOUBLE, fast).first_failure.verdict == "timeout"


def test_stdin_main_guard_and_sys_stdin(cfg):
    code = "import sys\ndef main():\n    print(int(sys.stdin.read()) * 2)\nif __name__ == '__main__':\n    main()"
    assert grade(code, DOUBLE, cfg.sandbox).passed
    assert grade("print(int(open(0).read()) * 2)", DOUBLE, cfg.sandbox).passed


def test_functional(cfg):
    good = (
        "class Solution:\n"
        "    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"  # List z prelude, bez importu
        "        seen = {}\n"
        "        for i, x in enumerate(nums):\n"
        "            if target - x in seen:\n"
        "                return (seen[target - x], i)\n"  # krotka zamiast listy jest OK
        "            seen[x] = i\n"
    )
    assert grade(good, TWO_SUM, cfg.sandbox).passed
    bad = "class Solution:\n    def twoSum(self, nums, target):\n        return [1, 0]\n"
    assert grade(bad, TWO_SUM, cfg.sandbox).first_failure.verdict == "wrong_answer"
    wrong_name = "class Solution:\n    def two_sum(self, nums, target):\n        return [0, 1]\n"
    assert grade(wrong_name, TWO_SUM, cfg.sandbox).first_failure.verdict == "setup_error"


def test_run_all_public_without_stopping(cfg):
    task = make_task("stdin", public=[("1\n", "2\n"), ("2\n", "5\n"), ("3\n", "6\n")])
    r = run_tests("print(int(input()) * 2)", task, task.public_tests, cfg.sandbox, stop_on_failure=False)
    assert [o.verdict for o in r.outcomes] == ["pass", "wrong_answer", "pass"]


def test_sandbox_output_and_cleanup(cfg):
    r = execute("import os\nprint(os.path.samefile(os.getcwd(), os.environ['HOME']))\nprint(os.environ.get('VIRTUAL_ENV'))", cfg.sandbox)
    assert r.ok and r.stdout.split() == ["True", "None"]
    small = cfg.sandbox.model_copy(update={"max_file_mb": 1})
    r = execute("while True: print('x' * 1000)", small)
    assert r.status in ("output_limit", "timeout")
