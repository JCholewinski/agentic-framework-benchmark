from pathlib import Path

import pytest

from bench.config import load_config
from bench.tasks import Task, TestCase

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path):
    c = load_config(ROOT / "configs" / "pilot.yaml")
    proxy = c.proxy.model_copy(update={"log_dir": str(tmp_path / "proxy")})
    return c.model_copy(update={"proxy": proxy})


def make_task(test_type="stdin", public=(), private=(), func_name=None) -> Task:
    return Task(
        question_id="t1", title="t", platform="atcoder" if test_type == "stdin" else "leetcode",
        difficulty="easy", statement="...", starter_code="", test_type=test_type, func_name=func_name,
        public_tests=tuple(TestCase(input=i, output=o) for i, o in public),
        private_tests=tuple(TestCase(input=i, output=o) for i, o in private),
        contest_id="c", contest_date="2025-01-01T00:00:00",
    )
