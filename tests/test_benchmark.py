"""Tests for benchmark orchestration."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from eval import benchmark


class DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return list(range(len(text)))


class DummyModel:
    pass


class CountingEnv:
    instances = 0

    def __init__(self):
        type(self).instances += 1


def test_evaluate_model_reuses_single_environment(monkeypatch):
    """Evaluation should construct at most one mock env per run."""
    CountingEnv.instances = 0
    env_ids = []

    def fake_run_agentic_inference(
        model, tokenizer, question, max_steps=5, verbose=False, env=None
    ):
        env_ids.append(id(env))
        return "Paris", "<answer>Paris</answer>", 0

    monkeypatch.setattr(benchmark, "MockSearchEnv", CountingEnv)
    monkeypatch.setattr(benchmark, "run_agentic_inference", fake_run_agentic_inference)

    dataset = [
        {"question": "Q1", "answer_ground_truth": "Paris"},
        {"question": "Q2", "answer_ground_truth": "Paris"},
    ]

    results = benchmark.evaluate_model(
        DummyModel(),
        DummyTokenizer(),
        dataset,
        max_steps=2,
        verbose=False,
    )

    assert CountingEnv.instances == 1
    assert len(set(env_ids)) == 1
    assert results.correct_samples == 2
