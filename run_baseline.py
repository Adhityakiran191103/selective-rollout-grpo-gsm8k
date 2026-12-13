"""Train the uniform-rollout GRPO baseline and evaluate the saved LoRA adapter."""

import argparse
import gc
import json
import math
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import distributions, version
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer

from gsm8k import (
    DATA_REVISION, DATASET, HOLDOUT_POOL, SPLIT_SEED, SYSTEM_PROMPT, TRAIN_FILE,
    final_answer, load_source, prepare_examples, split_ids,
)


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
EVAL_BATCH_SIZE = 8
LORA = {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"], "lora_dropout": 0.0}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def record_sample(stream, phase, row_id, gold, completion, ids, eos_id, step=None):
    predicted = final_answer(completion)
    row = {
        "phase": phase, "row_id": row_id, "gold": gold, "prediction": predicted,
        "reward": int(predicted == gold), "completion_tokens": len(ids),
        "ended_with_eos": ids[-1] == eos_id, "completion": completion, "completion_ids": ids,
    }
    if step is not None:
        row["step"] = step
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row["reward"]


def load_model(device):
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, dtype=dtype,
        attn_implementation="eager" if device.type == "mps" else "sdpa",
    )
    return model.to(device)


class FiniteMetrics(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        for name in ("loss", "grad_norm", "kl"):
            if name in (logs or {}) and not math.isfinite(logs[name]):
                raise FloatingPointError(f"Nonfinite {name} at optimizer step {state.global_step}")


def train(examples, tokenizer, config, output):
    model = load_model(config.device)
    base_parameters = model.num_parameters()
    with (output / "rollouts.jsonl").open("x", encoding="utf-8") as stream:
        def exact_match(completions, completion_ids, row_id, gold, trainer_state, **kwargs):
            rewards = []
            for text, ids, index, answer in zip(completions, completion_ids, row_id, gold, strict=True):
                reward = record_sample(
                    stream, "train", index, answer, text, ids, tokenizer.eos_token_id,
                    step=trainer_state.global_step + 1,
                )
                rewards.append(reward)
            stream.flush()
            return rewards

        trainer = GRPOTrainer(
            model=model, args=config, processing_class=tokenizer, reward_funcs=exact_match,
            train_dataset=Dataset.from_list(examples),
            peft_config=LoraConfig(task_type="CAUSAL_LM", revision=MODEL_REVISION, **LORA),
            callbacks=[FiniteMetrics()],
        )
        initial = {
            name: p.detach().float().cpu().clone()
            for name, p in trainer.model.named_parameters() if p.requires_grad
        }
        if not initial or any(".lora_" not in name for name in initial):
            raise RuntimeError("Expected only the LoRA parameters to be trainable.")
        start = time.perf_counter()
        trainer.train()
        elapsed = time.perf_counter() - start

    delta_squared = sum(
        (p.detach().float().cpu() - initial[name]).square().sum().item()
        for name, p in trainer.model.named_parameters() if name in initial
    )
    adapter_dir = output / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "README.md").write_text(
        f"---\nbase_model: {MODEL}\nlibrary_name: peft\n---\n\n"
        "# GSM8K GRPO adapter\n\n"
        "Load these weights on the base-model revision in adapter_config.json. "
        "The training configuration and paired evaluation accompany the adapter. "
        "[Run settings](../run.json) · [Results](../summary.json)\n",
        encoding="utf-8",
    )
    trainer.model.save_pretrained(adapter_dir, save_embedding_layers=False)
    write_json(output / "training.json", {
        "base_parameters": base_parameters,
        "trainable_parameters": sum(p.numel() for p in initial.values()),
        "adapter_delta_l2": math.sqrt(delta_squared),
        "optimizer_steps": trainer.state.global_step,
        "training_wall_seconds": elapsed,
        "history": trainer.state.log_history,
    })


@torch.inference_mode()
def evaluate(model, tokenizer, examples, config, phase, output):
    model.eval()
    generation = GenerationConfig(
        do_sample=False, max_new_tokens=config.max_completion_length, use_cache=True,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    with (output / f"{phase}.jsonl").open("x", encoding="utf-8") as stream:
        for start in range(0, len(examples), EVAL_BATCH_SIZE):
            batch = examples[start : start + EVAL_BATCH_SIZE]
            inputs = tokenizer(
                [row["prompt"] for row in batch], padding=True, truncation=True,
                max_length=config.max_prompt_length, add_special_tokens=False, return_tensors="pt",
            ).to(config.device)
            generated = model.generate(
                **inputs, generation_config=generation, use_model_defaults=False, disable_compile=True,
            )
            completions = generated[:, inputs.input_ids.shape[1]:].tolist()
            for row, ids in zip(batch, completions, strict=True):
                ended = tokenizer.eos_token_id in ids
                if ended:
                    ids = ids[: ids.index(tokenizer.eos_token_id) + 1]
                text = tokenizer.decode(ids, skip_special_tokens=True)
                record_sample(stream, phase, row["row_id"], row["gold"], text, ids, tokenizer.eos_token_id)
            stream.flush()
            print(f"{phase} evaluation {start + len(batch)}/{len(examples)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-prompts", type=int, default=16)
    parser.add_argument("--eval-prompts", type=int, default=24)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="A new directory for the adapter, samples and metrics.")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.max_new_tokens + 512 > 32768:
        parser.error("Choose a positive completion cap within the model's 32,768-token context.")
    output = args.output or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if output.exists():
        parser.error(f"{output} already exists. Choose a new run directory.")

    source = load_source()
    train_ids, eval_ids = split_ids(len(source), args.train_prompts, args.eval_prompts)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=MODEL_REVISION, padding_side="left", truncation_side="left",
    )
    training = prepare_examples(source, train_ids, tokenizer)
    validation = prepare_examples(source, eval_ids, tokenizer)
    sampling = {
        "num_generations": 4, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
        "repetition_penalty": 1.0, "max_prompt_length": 512, "max_completion_length": args.max_new_tokens,
    }
    optimization = {
        "loss_type": "grpo", "scale_rewards": "group", "num_iterations": 1,
        "epsilon": 0.2, "beta": 0.04, "learning_rate": 5e-5, "lr_scheduler_type": "constant",
        "optim": "adamw_torch", "weight_decay": 0.0, "max_grad_norm": 1.0,
        "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4,
        "gradient_checkpointing": False, "max_steps": len(training), "torch_empty_cache_steps": 1,
    }
    config = GRPOConfig(
        output_dir=str(output), seed=args.seed, data_seed=args.seed,
        **sampling, **optimization, bf16=False, fp16=torch.cuda.is_available(),
        remove_unused_columns=False, dataloader_pin_memory=False, report_to="none",
        save_strategy="no", logging_steps=1, logging_nan_inf_filter=False, disable_tqdm=True,
    )
    if config.world_size != 1:
        parser.error("Run this single-device experiment with one Python process.")
    output.mkdir(parents=True, exist_ok=False)
    set_seed(args.seed)
    packages = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())
    (output / "environment.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    write_json(output / "run.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL, "model_revision": MODEL_REVISION, "dataset": DATASET,
        "dataset_revision": DATA_REVISION, "source_file": TRAIN_FILE, "source_rows": len(source),
        "split_seed": SPLIT_SEED, "holdout_pool": HOLDOUT_POOL, "training_seed": args.seed,
        "train_ids": train_ids, "validation_ids": eval_ids, "system_prompt": SYSTEM_PROMPT,
        "sampling": sampling, "optimization": optimization, "lora": LORA,
        "eval_decoding": "greedy", "eval_batch_size": EVAL_BATCH_SIZE,
        "device": str(config.device), "base_dtype": "float16" if config.device.type == "cuda" else "float32",
        "attention": "eager" if config.device.type == "mps" else "sdpa", "fp16_amp": config.fp16,
        "platform": platform.platform(), "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "torch", "transformers", "trl", "peft", "datasets", "accelerate", "huggingface-hub",
        )},
    })
    print(f"Training on {config.device} with {len(training)} prompt groups. Output in {output}", flush=True)
    train(training, tokenizer, config, output)
    gc.collect()
    if config.device.type == "mps":
        torch.mps.empty_cache()
    elif config.device.type == "cuda":
        torch.cuda.empty_cache()

    # Reload both checkpoints. The two measurements use the same prompts and decoding.
    base = load_model(config.device)
    evaluate(base, tokenizer, validation, config, "base", output)
    policy = PeftModel.from_pretrained(base, output / "adapter")
    evaluate(policy, tokenizer, validation, config, "grpo", output)

    from validate_run import validate
    summary = validate(output)
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
