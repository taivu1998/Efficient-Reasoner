import os

import torch

from src.config_parser import parse_args
from src.dataset import load_grpo_dataset
from src.model_utils import load_model_and_tokenizer
from src.rewards import create_reward_func_from_config
from src.tools import get_tools
from src.utils import seed_everything, setup_logging


def _import_trl():
    """Import TRL lazily so lightweight environments can still import this module."""
    try:
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GRPO training requires the optional dependency 'trl'. "
            "Install it with `pip install trl>=0.11.0`."
        ) from exc
    return GRPOConfig, GRPOTrainer


def resolve_resume_checkpoint(output_dir: str, requested: str = None) -> str:
    """Resolve an explicit or latest available checkpoint path."""
    if requested is not None:
        return requested

    if not os.path.exists(output_dir):
        return None

    checkpoints = [
        name
        for name in os.listdir(output_dir)
        if name.startswith("checkpoint-")
        and os.path.isdir(os.path.join(output_dir, name))
    ]
    if not checkpoints:
        return None

    checkpoint_nums = []
    for checkpoint in checkpoints:
        try:
            checkpoint_nums.append(int(checkpoint.replace("checkpoint-", "")))
        except ValueError:
            continue

    if not checkpoint_nums:
        return None

    return os.path.join(output_dir, f"checkpoint-{max(checkpoint_nums)}")


def create_trainer_kwargs(
    model, tokenizer, reward_func, training_args, dataset, tools=None
) -> dict:
    """Build the kwargs passed to GRPOTrainer."""
    kwargs = {
        "model": model,
        "processing_class": tokenizer,
        "reward_funcs": [reward_func],
        "args": training_args,
        "train_dataset": dataset,
    }
    if tools:
        kwargs["tools"] = tools
    return kwargs


def main():
    GRPOConfig, GRPOTrainer = _import_trl()

    config = parse_args()
    logger = setup_logging()
    seed_everything(config["project"]["seed"])

    logger.info("=" * 60)
    logger.info("Phase 2: EfficientReasoning GRPO Training")
    logger.info("=" * 60)
    logger.info(f"Output directory: {config['project']['output_dir']}")

    logger.info("Loading Datasets...")
    dataset = load_grpo_dataset(config)
    logger.info(f"Loaded {len(dataset)} training samples")

    logger.info("Loading Model...")
    model, tokenizer = load_model_and_tokenizer(config)
    logger.info("Model loaded successfully")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token")

    tools_config = config.get("tools", {})
    use_tools = tools_config.get("enabled", True)
    max_tool_calls = tools_config.get("max_tool_calls", 5)

    tools = None
    if use_tools:
        logger.info("Loading tools for GRPO training...")
        try:
            tools = get_tools()
            logger.info(f"Loaded {len(tools)} tools: {[tool.__name__ for tool in tools]}")
        except Exception as exc:
            logger.warning(f"Failed to load tools: {exc}. Continuing without tools.")

    reward_func = create_reward_func_from_config(config)
    logger.info(f"Reward weights: {config.get('rewards', {})}")

    output_dir = config["project"]["output_dir"]
    training_config = config["training"]
    resume_from_checkpoint = resolve_resume_checkpoint(
        output_dir, training_config.get("resume_from_checkpoint")
    )
    if resume_from_checkpoint and os.path.exists(resume_from_checkpoint):
        logger.info(f"Resuming from checkpoint: {resume_from_checkpoint}")

    max_seq_length = config["model"].get("max_seq_length", 2048)
    training_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=training_config["batch_size"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        num_generations=training_config["num_generations"],
        max_steps=training_config["max_steps"],
        logging_steps=training_config["logging_steps"],
        save_steps=training_config["save_steps"],
        save_total_limit=training_config.get("save_total_limit", 3),
        beta=training_config["beta"],
        max_prompt_length=max_seq_length // 2,
        max_completion_length=max_seq_length // 2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to=training_config.get("report_to", "none"),
        gradient_checkpointing=True,
        max_tool_calling_iterations=max_tool_calls if tools else 0,
        resume_from_checkpoint=resume_from_checkpoint,
    )

    logger.info("Initializing GRPOTrainer...")
    logger.info(f"Tool support: {'enabled' if tools else 'disabled'}")
    trainer_kwargs = create_trainer_kwargs(
        model=model,
        tokenizer=tokenizer,
        reward_func=reward_func,
        training_args=training_args,
        dataset=dataset,
        tools=tools,
    )
    trainer = GRPOTrainer(**trainer_kwargs)

    logger.info("=" * 60)
    logger.info("Starting GRPO Training Loop")
    logger.info("=" * 60)
    logger.info(f"Training for {training_config['max_steps']} steps")
    logger.info(
        "Batch size: %s x %s = %s",
        training_config["batch_size"],
        training_config["gradient_accumulation_steps"],
        training_config["batch_size"]
        * training_config["gradient_accumulation_steps"],
    )
    logger.info(f"Num generations (G): {training_config['num_generations']}")
    logger.info(f"KL penalty (beta): {training_config['beta']}")
    logger.info(f"Learning rate: {training_config['learning_rate']}")
    logger.info(f"LR scheduler: {training_config.get('lr_scheduler', 'linear')}")
    logger.info(f"Max tool calls per response: {max_tool_calls if tools else 'N/A'}")

    try:
        trainer.train()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user. Saving checkpoint...")
        trainer.save_model(os.path.join(output_dir, "checkpoint-interrupted"))
    except Exception as exc:
        logger.error(f"Training failed with error: {exc}")
        raise

    final_path = os.path.join(output_dir, "checkpoint-final")
    logger.info(f"Saving Final Model to {final_path}")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)

    import yaml

    config_path = os.path.join(final_path, "training_config.yaml")
    with open(config_path, "w") as handle:
        yaml.dump(config, handle)

    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info(f"Model saved to: {final_path}")
    logger.info("=" * 60)


__all__ = ["create_trainer_kwargs", "resolve_resume_checkpoint", "main"]
