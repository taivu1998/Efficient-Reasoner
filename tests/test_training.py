"""Tests for training helpers."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.grpo_training import create_trainer_kwargs, resolve_resume_checkpoint


def test_create_trainer_kwargs_includes_required_fields():
    kwargs = create_trainer_kwargs(
        model="model",
        tokenizer="tokenizer",
        reward_func="reward",
        training_args="args",
        dataset="dataset",
        tools=["tool"],
    )

    assert kwargs["model"] == "model"
    assert kwargs["processing_class"] == "tokenizer"
    assert kwargs["reward_funcs"] == ["reward"]
    assert kwargs["args"] == "args"
    assert kwargs["train_dataset"] == "dataset"
    assert kwargs["tools"] == ["tool"]


def test_resolve_resume_checkpoint_returns_none_for_missing_dir(tmp_path):
    missing = tmp_path / "missing"
    assert resolve_resume_checkpoint(str(missing)) is None
