"""Re-score saved completions, check the optimizer trace, and reproduce the run summary."""

import argparse
import json
import math
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import file_digest
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer

from gsm8k import DATA_REVISION, DATASET, TRAIN_FILE, final_answer, load_source, split_ids


def require(condition, message):
    if not condition:
        raise ValueError(message)


def totals(rows):
    correct = sum(row["reward"] for row in rows)
    return {
        "completions": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "parseable": sum(row["prediction"] is not None for row in rows),
        "truncated": sum(not row["ended_with_eos"] for row in rows),
        "completion_tokens": sum(row["completion_tokens"] for row in rows),
    }


def validate(output: Path) -> dict:
    meta = json.loads((output / "run.json").read_text())
    train = json.loads((output / "training.json").read_text())
    require((meta["dataset"], meta["dataset_revision"], meta["source_file"])
            == (DATASET, DATA_REVISION, TRAIN_FILE), "GSM8K source mismatch")
    source = load_source()
    tokenizer = AutoTokenizer.from_pretrained(meta["model"], revision=meta["model_revision"])
    train_ids, eval_ids = meta["train_ids"], meta["validation_ids"]
    require((train_ids, eval_ids) == split_ids(len(source), len(train_ids), len(eval_ids)),
            "The saved IDs differ from the seeded split")
    questions = {i: " ".join(source[i]["question"].casefold().split()) for i in train_ids + eval_ids}
    require(len(set(questions.values())) == len(train_ids) + len(eval_ids), "Duplicate question in the split")
    gold = {i: Decimal(source[i]["answer"].rsplit("####", 1)[1].strip().replace(",", "")) for i in questions}
    cap = meta["sampling"]["max_completion_length"]
    group_size = meta["sampling"]["num_generations"]
    groups = defaultdict(list)
    scores = {}
    summary = {}
    for phase, filename in (("train", "rollouts"), ("base", "base"), ("grpo", "grpo")):
        rows = [json.loads(line) for line in (output / f"{filename}.jsonl").read_text().splitlines()]
        expected = train_ids if phase == "train" else eval_ids
        repeats = group_size if phase == "train" else 1
        require(Counter(row["row_id"] for row in rows) == Counter({i: repeats for i in expected}),
                f"Unexpected row counts in {phase}")
        for row in rows:
            i = row["row_id"]
            prediction = final_answer(row["completion"])
            reward = int(prediction is not None and Decimal(prediction) == gold[i])
            require(row["phase"] == phase and Decimal(row["gold"]) == gold[i], f"Metadata mismatch at row {i}")
            require((prediction, reward) == (row["prediction"], row["reward"]), f"Score mismatch at row {i}")
            require(1 <= row["completion_tokens"] <= cap, f"Invalid token count at row {i}")
            require(row["ended_with_eos"] or row["completion_tokens"] == cap, f"Unexplained stop at row {i}")
            ids = row["completion_ids"]
            require(len(ids) == row["completion_tokens"] and tokenizer.eos_token_id not in ids[:-1],
                    f"Token sequence length mismatch at row {i}")
            require((ids[-1] == tokenizer.eos_token_id) == row["ended_with_eos"], f"Wrong stop flag at row {i}")
            require(tokenizer.decode(ids, skip_special_tokens=True) == row["completion"], f"Decode mismatch at row {i}")
            if phase == "train":
                groups[row["step"]].append(row)
        summary[phase] = totals(rows)
        if phase != "train":
            scores[phase] = {row["row_id"]: row["reward"] for row in rows}

    n_steps = len(train_ids)
    steps = [entry for entry in train["history"] if "grad_norm" in entry]
    require(train["optimizer_steps"] == n_steps and len(steps) == n_steps, "Optimizer step count mismatch")
    require(set(groups) == set(range(1, n_steps + 1)), "Unexpected rollout step IDs")
    all_right = all_wrong = zero_variance_tokens = 0
    for step, entry in enumerate(steps, 1):
        group = groups[step]
        require(len(group) == group_size and len({r["row_id"] for r in group}) == 1, "Broken GRPO group")
        n_right = sum(r["reward"] for r in group)
        all_right += n_right == group_size
        all_wrong += n_right == 0
        equal = n_right in (0, group_size)
        group_tokens = sum(r["completion_tokens"] for r in group)
        if equal:
            zero_variance_tokens += group_tokens
        require(entry["step"] == step and math.isclose(entry["reward"], n_right / group_size),
                f"Logged reward differs at step {step}")
        require(entry["frac_reward_zero_std"] == float(equal), f"Logged reward variance differs at step {step}")
        require(math.isclose(entry["completions/mean_length"], group_tokens / group_size),
                f"Logged token counts differ at step {step}")
        require(all(math.isfinite(entry[k]) for k in ("loss", "grad_norm", "kl")), f"Nonfinite training at step {step}")

    adapter_file = output / "adapter" / "adapter_model.safetensors"
    with adapter_file.open("rb") as stream:
        adapter_sha256 = file_digest(stream, "sha256").hexdigest()
    weights = load_file(adapter_file)
    require(sum(w.numel() for w in weights.values()) == train["trainable_parameters"],
            "Saved adapter size differs from the trainable parameter count")
    require(all(torch.isfinite(w).all().item() for w in weights.values()), "Nonfinite adapter weights")
    adapter_config = json.loads((output / "adapter" / "adapter_config.json").read_text())
    require((adapter_config["base_model_name_or_path"], adapter_config["revision"])
            == (meta["model"], meta["model_revision"]), "Saved adapter points to a different base model")
    mixed = n_steps - all_right - all_wrong
    nonzero = sum(step["grad_norm"] > 0 for step in steps)
    delta = train["adapter_delta_l2"]
    require(math.isfinite(delta), "Nonfinite adapter change")
    if mixed:
        require(nonzero > 0 and delta > 0, "Mixed rewards produced no measured parameter update")
        require(any("lora_B" in key and torch.count_nonzero(w).item() for key, w in weights.items()),
                "The saved adapter has no active LoRA update")
    summary["train"].update({
        "prompt_groups": n_steps, "mixed_reward_groups": mixed, "zero_variance_groups": all_right + all_wrong,
        "zero_variance_completion_tokens": zero_variance_tokens,
        "all_correct_groups": all_right, "all_wrong_groups": all_wrong, "optimizer_steps": n_steps,
        "nonzero_gradient_steps": nonzero, "adapter_delta_l2": delta, "adapter_sha256": adapter_sha256,
        "max_preclip_grad_norm": max(step["grad_norm"] for step in steps),
        "steps_above_clip_norm": sum(step["grad_norm"] > meta["optimization"]["max_grad_norm"] for step in steps),
        "training_wall_seconds": train["training_wall_seconds"],
    })
    gained = sum(scores["grpo"][i] > scores["base"][i] for i in eval_ids)
    lost = sum(scores["grpo"][i] < scores["base"][i] for i in eval_ids)
    summary["paired_validation"] = {
        "questions": len(eval_ids), "gained": gained, "lost": lost,
        "accuracy_change_percentage_points": 100 * (gained - lost) / len(eval_ids),
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    result = validate(args.run_directory)
    saved = args.run_directory / "summary.json"
    if saved.exists():
        require(result == json.loads(saved.read_text()), "Recomputed metrics differ from summary.json")
    print(json.dumps(result, indent=2))
