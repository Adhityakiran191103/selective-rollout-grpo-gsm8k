"""Compare the CPU and Apple GPU LoRA gradients on a saved GRPO rollout group."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.trainer.utils import selective_log_softmax

from gsm8k import load_source, prepare_examples


def gradient(model, prompt, group, pad_id, beta, device):
    """Evaluate one on-policy GRPO gradient at fixed weights, without updating them."""
    model.to(device).eval()
    model.zero_grad(set_to_none=True)
    rewards = torch.tensor([row["reward"] for row in group], dtype=torch.float32)
    advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
    width = max(len(row["completion_ids"]) for row in group)
    for row, advantage in zip(group, advantages, strict=True):
        ids = row["completion_ids"]
        padding = width - len(ids)
        sequence = torch.tensor([prompt + ids + [pad_id] * padding], device=device)
        mask = torch.tensor([[1] * (len(prompt) + len(ids)) + [0] * padding], device=device)

        def log_probs():
            output = model(input_ids=sequence, attention_mask=mask, use_cache=False, logits_to_keep=width + 1)
            return selective_log_softmax(output.logits[:, :-1], sequence[:, -width:])

        with torch.no_grad(), model.disable_adapter():
            reference = log_probs()
        policy = log_probs()
        # At the current policy the ratio is one and lies inside the clipping interval.
        ratio = (policy - policy.detach()).exp()
        diff = reference - policy
        token_loss = -advantage.item() * ratio + beta * (diff.exp() - diff - 1)
        loss = (token_loss * mask[:, -width:]).sum() / (len(ids) * len(group))
        loss.backward()
    return torch.cat([p.grad.detach().cpu().double().flatten() for p in model.parameters() if p.requires_grad])


def compare(output, step):
    meta = json.loads((output / "run.json").read_text())
    groups = defaultdict(list)
    for line in (output / "rollouts.jsonl").read_text().splitlines():
        row = json.loads(line)
        groups[row["step"]].append(row)
    if step is None:
        step = next((s for s, rows in groups.items() if len({r["reward"] for r in rows}) > 1), None)
    group = groups.get(step, [])
    if len(group) != meta["sampling"]["num_generations"] or len({r["row_id"] for r in group}) != 1:
        raise ValueError(f"No complete prompt group at step {step}")
    model_id, revision = meta["model"], meta["model_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    example = prepare_examples(load_source(), [group[0]["row_id"]], tokenizer)[0]
    prompt = tokenizer.encode(example["prompt"], add_special_tokens=False)[-meta["sampling"]["max_prompt_length"]:]
    base = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=torch.float32, attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base, output / "adapter", is_trainable=True)
    args = (model, prompt, group, tokenizer.pad_token_id, meta["optimization"]["beta"])
    cpu = gradient(*args, "cpu")
    mps = gradient(*args, "mps")
    cpu_norm = cpu.norm().item()
    if cpu_norm == 0:
        raise ValueError("This group's CPU gradient is zero. Select a mixed-reward group for the comparison.")
    return {
        "torch": torch.__version__, "weights": "saved adapter", "rollout_step": step, "row_id": group[0]["row_id"],
        "cpu_gradient_l2": cpu_norm, "mps_gradient_l2": mps.norm().item(),
        "relative_l2_difference": (mps - cpu).norm().item() / cpu_norm,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--step", type=int, help="Defaults to the first group with mixed rewards.")
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        parser.error("This hardware check requires an Apple GPU with MPS.")
    torch.set_num_threads(5)
    result = compare(args.run_directory, args.step)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not math.isfinite(result["relative_l2_difference"]) or result["relative_l2_difference"] > 0.01:
        raise SystemExit("The Apple GPU gradient differs from the CPU reference by more than 1%.")
