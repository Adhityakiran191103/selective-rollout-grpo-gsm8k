# Month 2 • A GRPO baseline on GSM8K

This experiment establishes the uniform-rollout comparison for the 200-hour selective-rollout project. Every selected training question receives four sampled answers. The experiment measures what those samples cost, how often they give GRPO a reward difference to learn from, and how the saved policy performs on held-out questions.

[Study guide (PDF)](output/pdf/Month-2-GRPO-Study-Guide.pdf) · [Presentation with speaker notes (PowerPoint)](output/slides/Month-2-Presentation.pptx)

## Recorded baseline

The original Qwen checkpoint and the saved GRPO adapter each answered the same 24 held-out questions once using greedy decoding.

| Policy | Exact matches | Accuracy | Parseable final answers | Reached token cap without EOS |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen | 8/24 | 33.3% | 15/24 | 1/24 |
| Qwen with the GRPO adapter | 12/24 | 50.0% | 17/24 | 1/24 |

Four questions changed from incorrect to correct under the scoring rule. The other 20 kept their previous correctness. In rows 741 and 295 the original model already gave the right number in prose or in a box. The adapter supplied the required final line. In rows 781 and 7287 the numeric answers changed from 235 to 705 and from 10 to 5. For row 781, buying three copies at each price costs `3 × (100 + 50 + 85) = 705`. The 16.7-percentage-point difference comes from one seed and four changed scores. The project’s larger comparisons will need to establish how well it generalizes. [Original outputs](results/month2/base.jsonl) · [Adapter outputs](results/month2/grpo.jsonl)

**Training cost.** Sixteen training prompts generated 64 rollouts and 3,209 completion tokens. Eight groups had mixed rewards. The other eight each earned four zeros and used 1,215 tokens, or 37.9% of training generation. This measures how often the uniform baseline paid for a group with zero reward advantage. Whether the same prompts stay uninformative in later epochs is a separate measurement for the selective-rollout experiment. [Verified metrics](results/month2/summary.json)

**Optimizer check.** Training took 145.7 seconds on the local GPU, excluding evaluation. The trainer completed 16 optimizer steps over 1,089,536 trainable parameters. Fifteen steps had nonzero gradient norms. The first group earned four zeros while the policy still matched the reference, so its gradient was zero. The final adapter’s parameter change had an L2 norm of 0.2327. [Training trace](results/month2/training.json)

## Model and environment

I chose Qwen2.5-1.5B-Instruct because it fits the project’s 1.5B–3B size range and accepts the answer-format instruction directly. It is an Apache-2.0 causal language model with 1.54 billion parameters. It generates an answer one token at a time. Its 28 transformer layers use grouped-query attention, with 12 query heads sharing two sets of keys and values. Sharing reduces the memory needed to cache previous tokens during a rollout. The tokenizer’s chat template marks the system instruction, the user’s question and the start of the assistant’s answer. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)

The training script freezes the original weights and fits rank-8 LoRA adapters on the query and value projections in every layer. This makes the optimizer state small and lets the trainer obtain a reference policy by temporarily disabling the adapters. Both policies use the same pinned model and tokenizer revision. [TRL GRPOTrainer documentation](https://huggingface.co/docs/trl/v0.23.1/en/grpo_trainer)

The local environment uses Python 3.11, PyTorch, Transformers, TRL and PEFT. To recreate it in a fresh checkout, run the following from the project directory. The first run downloads about 3.1 GB of public model weights into the Hugging Face cache.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

To run the experiment with the installed environment, use the commands below. Each training invocation creates a new directory under `runs/`. The measured hardware is an Apple M1 Max GPU with 32 GB of unified memory. The Mac run uses FP32 and PyTorch’s MPS backend. On a single CUDA GPU, the script selects FP16 mixed precision. The dependency file pins each platform’s PyTorch version.

```sh
.venv/bin/python -m unittest -v
.venv/bin/python run_baseline.py --train-prompts 16 --eval-prompts 24 --max-new-tokens 256 --seed 42
```

## GSM8K and the score

GSM8K `main` contains 7,473 training questions and 1,319 official test questions. Each row has an English arithmetic word problem and a worked solution ending in `####` followed by the numeric answer. Only the question and a fixed formatting instruction enter the model prompt. The scorer reads the reference answer separately. [GSM8K dataset card](https://huggingface.co/datasets/openai/gsm8k) · [Original dataset repository](https://github.com/openai/grade-school-math)

A fixed shuffle of the official training rows, using seed 2026, reserves 256 rows for validation. This pilot takes the first 24 from that pool and the first 16 outside it for training. The pool stays fixed when the training budget grows. The official test split remains available for the later comparisons. All 7,473 gold answers passed numeric parsing. Across the 40 pilot prompts, the longest training and validation prompts were 137 and 175 tokens, respectively, within the 512-token input limit. The exact source revision and row IDs are saved with the run. [Run configuration](results/month2/run.json)

The **reward** is 1 when the last nonblank line contains `####` and a single number equal to the gold answer. Every other response earns 0. For example, `#### 1,200.00` matches `1200`. Signs, valid thousands separators and decimal zeros are handled exactly. An intermediate number or a final line with extra prose earns 0. **Accuracy** is correct responses divided by all evaluated questions, including formatting failures. The output also records how many answers could be parsed and how many reached the token cap. [Scoring implementation](gsm8k.py)

## One training step

1. Select the next training question and sample four completions at temperature 1.0, up to 256 new tokens each. The baseline uses every selected question once in a shuffled order.
2. Score each completion and subtract the group’s mean reward. TRL divides by the group’s sample standard deviation plus `0.0001`. In training row 4893, 40 boys and 120 girls need one counselor per eight children, so the gold answer is 20. The four predictions were `20`, `20`, an unparseable answer and `15`. Their rewards were `[1, 1, 0, 0]`, giving advantages of about `+0.87`, `+0.87`, `−0.87` and `−0.87`. Four equal rewards give four zero reward advantages.
3. Apply the GRPO loss on generated tokens, averaging within each completion. AdamW updates the adapters once per group. The learning rate is `5e-5`, the clipping range is `0.2`, and the KL coefficient is `0.04`. The reference-policy penalty can still contribute on a group with equal rewards. With one on-policy update per group, the probability ratio starts at one. A near-zero mean loss can coexist with a nonzero policy gradient. [GRPO paper](https://arxiv.org/abs/2402.03300) · [Versioned trainer documentation](https://huggingface.co/docs/trl/v0.23.1/en/grpo_trainer)
4. Save the adapter, reload the original model and evaluate it, then load the saved adapter and evaluate it on the identical questions. Each policy produces one greedy completion per question with the same prompt and token cap. This measures single-answer exact match.

Training rollout cost is recorded as **sample count** and **generated token count**. Token counts exclude the prompt and batch padding and include the end-of-sequence token when generated. Evaluation tokens are reported separately. Training wall time includes generation, scoring and optimizer updates. [Training and evaluation code](run_baseline.py)

## Verify the saved experiment

```sh
.venv/bin/python validate_run.py results/month2
```

The validator reloads the pinned GSM8K source, checks for overlapping questions, decodes the saved token IDs, re-scores every completion and reconciles each group’s rewards and token counts with the trainer trace. It also checks the optimizer steps, finite gradients, saved adapter tensors and the measured change in adapter weights. It compares the adapter checksum and all recomputed metrics with the saved summary. [Validator](validate_run.py)

| Evidence | Contents |
| --- | --- |
| [Run configuration](results/month2/run.json) | Dataset and model revisions, split IDs, seeds, hyperparameters and installed library versions |
| [Python environment](results/month2/environment.txt) | Complete package-version snapshot for the measured Mac run |
| [Training rollouts](results/month2/rollouts.jsonl) | Generated token IDs and text, parsed value, reward, length and source row for every training sample |
| [Optimizer trace](results/month2/training.json) | Per-step reward, gradient norm and KL, parameter counts and elapsed training time |
| [Original model outputs](results/month2/base.jsonl) · [GRPO outputs](results/month2/grpo.jsonl) | Paired held-out predictions with the same scoring rule |
| [LoRA adapter](results/month2/adapter/adapter_model.safetensors) | Trained weights for the pinned Qwen checkpoint |
| [Summary](results/month2/summary.json) | Recomputed accuracy, rollout costs and counts of equal-reward groups |

### Apple GPU gradient check

An initial FP16 run reached a nonfinite loss at step 7. A subsequent FP32 check with PyTorch 2.8 found a large discrepancy between the CPU and MPS adapter gradients on the same weights and four responses. Updating to PyTorch 2.15 reduced the relative difference on that diagnostic group from 270% to 0.06%. The reported pilot starts again from the original Qwen checkpoint on the updated backend.

To repeat the check on the delivered adapter, run the command below on an Apple GPU. It evaluates the same four responses at the saved weights on each device and compares the full LoRA gradient before clipping. On training row 4893 the relative L2 difference was 0.036%. [Gradient comparison code](check_mps_gradient.py) · [Measured comparison](results/month2/gradient-check.json)

```sh
.venv/bin/python check_mps_gradient.py results/month2 --step 2
```
