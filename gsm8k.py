"""GSM8K prompts, held-out rows and the exact-match reward used by the baseline."""

import random
import re
from decimal import Decimal

from datasets import Dataset
from huggingface_hub import hf_hub_download


DATASET = "openai/gsm8k"
DATA_REVISION = "740312add88f781978c0658806c59bc2815b9866"
TRAIN_FILE = "main/train-00000-of-00001.parquet"
SPLIT_SEED = 2026
HOLDOUT_POOL = 256
SYSTEM_PROMPT = (
    "Solve the math problem in a few short steps. Finish with a separate line "
    "of the form #### <number>. Put only the numerical answer after the four hashes."
)
NUMBER = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
FINAL_LINE = re.compile(r"####[ \t]*(" + NUMBER + r")")


def final_answer(text: str) -> str | None:
    """Return a canonical decimal string from the last nonblank line."""
    last_line = text.rstrip().rsplit("\n", 1)[-1].strip()
    match = FINAL_LINE.fullmatch(last_line)
    if not match:
        return None
    value = Decimal(match[1].replace(",", ""))
    if value == 0:
        return "0"
    digits = format(value, "f")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def load_source() -> Dataset:
    path = hf_hub_download(DATASET, TRAIN_FILE, repo_type="dataset", revision=DATA_REVISION)
    return Dataset.from_parquet(path)


def split_ids(size: int, n_train: int, n_eval: int) -> tuple[list[int], list[int]]:
    # Keep the validation pool fixed even if the training budget or training seed changes.
    if not 1 <= n_train <= size - HOLDOUT_POOL or not 1 <= n_eval <= HOLDOUT_POOL:
        raise ValueError(f"Choose 1–{size - HOLDOUT_POOL} train and 1–{HOLDOUT_POOL} validation rows.")
    ids = list(range(size))
    random.Random(SPLIT_SEED).shuffle(ids)
    return ids[HOLDOUT_POOL : HOLDOUT_POOL + n_train], ids[:n_eval]


def prepare_examples(source, ids, tokenizer) -> list[dict]:
    records = []
    for row_id in ids:
        row = source[row_id]
        gold = final_answer(row["answer"])
        if gold is None:
            raise ValueError(f"Missing numeric gold answer in GSM8K train row {row_id}")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["question"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        records.append({"row_id": row_id, "prompt": prompt, "gold": gold})
    return records
