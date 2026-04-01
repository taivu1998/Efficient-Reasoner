import argparse
import gc
import re
from typing import List, Optional, Tuple

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from src.config_parser import load_config
from src.dataset import SYSTEM_PROMPT
from src.mock_env import MockSearchEnv
from src.model_utils import cleanup_model, load_model_for_inference
from src.rewards import extract_xml_tag


DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_MAX_TOTAL_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_REPETITION_PENALTY = 1.1


class StopOnXMLTags(StoppingCriteria):
    """Stop generation once a closing XML tag appears in the recent output."""

    def __init__(self, tokenizer, stop_strings: List[str], decode_length: int = 50):
        self.tokenizer = tokenizer
        self.stop_strings = stop_strings
        self.decode_length = decode_length

    def __call__(self, input_ids, scores, **kwargs):
        generated_text = self.tokenizer.decode(
            input_ids[0][-self.decode_length :], skip_special_tokens=False
        )
        return any(stop_string in generated_text for stop_string in self.stop_strings)


class MaxTokensStoppingCriteria(StoppingCriteria):
    """Stop generation when the total token budget is exhausted."""

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens

    def __call__(self, input_ids, scores, **kwargs):
        return input_ids.shape[1] >= self.max_tokens


def detect_stuck_generation(
    generated_text: str, previous_text: str, threshold: int = 50
) -> bool:
    """Detect a generation loop that is making negligible progress."""
    if not previous_text:
        return False

    new_content = generated_text[len(previous_text) :]
    if len(new_content.strip()) < threshold:
        return True

    words = new_content.split()
    if len(words) < 10:
        return True

    return len(set(words)) < len(words) * 0.3


def find_unclosed_tag(text: str) -> Optional[str]:
    """Return the name of a currently unclosed XML tag, if present."""
    call_starts = len(re.findall(r"<\s*call\s*>", text, re.IGNORECASE))
    call_ends = len(re.findall(r"<\s*/\s*call\s*>", text, re.IGNORECASE))
    if call_starts > call_ends:
        return "call"

    obs_starts = len(re.findall(r"<\s*obs\s*>", text, re.IGNORECASE))
    obs_ends = len(re.findall(r"<\s*/\s*obs\s*>", text, re.IGNORECASE))
    if obs_starts > obs_ends:
        return "obs"

    return None


def _extract_search_query(call_content: str) -> str:
    """Parse search_wiki(...) tool calls while tolerating raw query text."""
    query_match = re.search(
        r'search_wiki\(["\']?(.*?)["\']?\)', call_content, re.IGNORECASE
    )
    if query_match:
        return query_match.group(1)
    return call_content.strip()


def run_agentic_inference(
    model,
    tokenizer,
    prompt: str,
    max_steps: int = 5,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
    verbose: bool = True,
    env: Optional[MockSearchEnv] = None,
) -> Tuple[str, str, int]:
    """Run the multi-step tool-augmented inference loop."""
    if env is None:
        env = MockSearchEnv()

    current_context = f"{SYSTEM_PROMPT}\n\nUser: {prompt}\nAssistant:"

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Question: {prompt}")
        print("=" * 60)

    num_tool_calls = 0
    full_trace = ""
    total_tokens_generated = 0
    previous_content = ""

    effective_max_length = min(tokenizer.model_max_length, max_total_tokens)
    max_new_per_step = min(max_new_tokens, effective_max_length // (max_steps + 1))

    stopping_criteria = StoppingCriteriaList(
        [
            StopOnXMLTags(tokenizer, ["</call>", "</answer>", "</thought>"], 30),
            MaxTokensStoppingCriteria(effective_max_length),
        ]
    )

    for step in range(max_steps):
        context_tokens = len(tokenizer.encode(current_context))
        if context_tokens >= effective_max_length - 100:
            if verbose:
                print(f"\n[Warning] Context length limit reached at step {step}")
            break

        if detect_stuck_generation(full_trace, previous_content):
            if verbose:
                print(
                    f"\n[Warning] Generation appears stuck at step {step}. Ending loop."
                )
            break

        inputs = tokenizer(
            current_context,
            return_tensors="pt",
            truncation=True,
            max_length=effective_max_length - max_new_per_step,
        ).to(model.device)

        try:
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_per_step,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    stopping_criteria=stopping_criteria,
                )
        except Exception as exc:
            if verbose:
                print(f"\n[Error] Generation failed: {exc}")
            break

        input_length = inputs["input_ids"].shape[1]
        new_tokens = outputs[0][input_length:]
        new_content = tokenizer.decode(new_tokens, skip_special_tokens=False)
        total_tokens_generated += len(new_tokens)

        if verbose:
            print(new_content, end="", flush=True)

        previous_content = full_trace
        full_trace += new_content
        current_context += new_content

        if "</call>" in new_content:
            num_tool_calls += 1
            call_content = extract_xml_tag(new_content, "call")
            query = _extract_search_query(call_content)

            obs = env.search(query)
            obs_str = f"\n<obs>{obs}</obs>\n"
            if verbose:
                print(obs_str, end="", flush=True)

            full_trace += obs_str
            current_context += obs_str
            previous_content = ""
            continue

        unclosed = find_unclosed_tag(new_content)
        if unclosed and "</answer>" not in new_content:
            if verbose:
                print(f"\n[Info] Found unclosed <{unclosed}> tag, continuing...")
            continue

        if "</answer>" in new_content:
            break

        if total_tokens_generated > max_total_tokens * 0.8:
            if verbose:
                print("\n[Warning] Approaching token limit. Ending loop.")
            break

    final_answer = extract_xml_tag(full_trace, "answer")
    if not final_answer and full_trace:
        final_answer = full_trace.split("</")[-1].split(">")[-1].strip()
        if not final_answer:
            final_answer = full_trace.strip().split("\n")[-1][:200]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Final Answer: {final_answer}")
        print(f"Tool Calls: {num_tool_calls}")
        print(f"Total Tokens Generated: {total_tokens_generated}")
        print("=" * 60)

    return final_answer, full_trace, num_tool_calls


def run_batch_inference(
    model, tokenizer, questions: List[str], max_steps: int = 5, cleanup: bool = True
) -> List[dict]:
    """Run inference over a batch of questions with shared mock search state."""
    env = MockSearchEnv()
    results = []

    for i, question in enumerate(questions):
        print(f"\n[{i + 1}/{len(questions)}] Processing...")
        answer, trace, num_calls = run_agentic_inference(
            model, tokenizer, question, max_steps, verbose=False, env=env
        )
        results.append(
            {
                "question": question,
                "answer": answer,
                "trace": trace,
                "num_tool_calls": num_calls,
            }
        )

        if len(answer) > 100:
            print(f"  Answer: {answer[:100]}...")
        else:
            print(f"  Answer: {answer}")
        print(f"  Tool calls: {num_calls}")

        if cleanup and i % 10 == 5 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Run agentic inference with trained model"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained LoRA adapter or model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Who is the director of the movie Inception?",
        help="Question to ask the model",
    )
    parser.add_argument(
        "--max-steps", type=int, default=5, help="Maximum number of agentic steps"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Maximum new tokens per generation",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Sampling temperature (0 to disable sampling)",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    print(f"Loading model from {args.checkpoint}...")
    try:
        model, tokenizer = load_model_for_inference(args.checkpoint, config)
        print("Model loaded successfully!")
    except Exception as exc:
        print(f"Error loading model: {exc}")
        return

    try:
        run_agentic_inference(
            model,
            tokenizer,
            args.query,
            args.max_steps,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
    finally:
        cleanup_model(model)
        gc.collect()


__all__ = [
    "DEFAULT_MAX_NEW_TOKENS",
    "DEFAULT_MAX_TOTAL_TOKENS",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_P",
    "DEFAULT_REPETITION_PENALTY",
    "StopOnXMLTags",
    "MaxTokensStoppingCriteria",
    "detect_stuck_generation",
    "find_unclosed_tag",
    "run_agentic_inference",
    "run_batch_inference",
    "main",
]
