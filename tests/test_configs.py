"""Wariant z mniejszym modelem różni się od pilotażu tylko modelem i długością kontekstu."""

from bench.config import load_config
from tests.conftest import ROOT


def test_small_model_config_differs_only_in_model():
    base = load_config(ROOT / "configs" / "pilot.yaml").model_dump()
    small = load_config(ROOT / "configs" / "pilot_9b.yaml").model_dump()
    assert small["model"]["hf_repo"] == "Intel/Qwen3.5-9B-int4-AutoRound"
    assert small["model"]["enable_thinking"] == base["model"]["enable_thinking"]
    for section in base:
        if section in ("model", "vllm"):
            continue
        assert small[section] == base[section], section
    differ = {k for k in base["vllm"] if base["vllm"][k] != small["vllm"][k]}
    assert differ == {"max_model_len"}
