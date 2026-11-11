"""Add 'Patient History Summary' to data/{train,val,test}.csv with vLLM (fast replacement for step 3
of scripts/prepare_data.py).

Same system prompt and sampling as LA-CDM's scripts/create_data_with_summaries.py (temperature 1.0,
top_p 1.0, up to 512 new tokens), but batched through vLLM instead of one Hugging Face generate()
call per patient, and seeded per patient so a rerun reproduces the same summaries.

    python scripts/threshold/summarize_histories_vllm.py --data_dir data --model /path/to/Llama-3.1-8B-Instruct
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))  # scripts/
from create_data_with_summaries import SYSTEM_PROMPT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=269)
    ap.add_argument("--overwrite", action="store_true", help="re-summarize rows that already have a summary")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=8192, seed=args.seed)
    tok = llm.get_tokenizer()

    for split in ("train", "val", "test"):
        path = os.path.join(args.data_dir, f"{split}.csv")
        df = pd.read_csv(path)
        if "Patient History Summary" not in df or args.overwrite:
            df["Patient History Summary"] = None
        todo = df.index[df["Patient History Summary"].isna()].tolist()
        print(f"[summaries] {split}: {len(df)} patients, {len(todo)} to summarize")
        if not todo:
            continue
        prompts, params = [], []
        for i in todo:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": str(df.at[i, "Patient History"])}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            params.append(SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_new_tokens,
                                         seed=args.seed + int(i)))
        outs = llm.generate(prompts, params)
        for i, o in zip(todo, outs):
            df.at[i, "Patient History Summary"] = o.outputs[0].text.strip()
        df.to_csv(path, index=False)
        lens = df["Patient History Summary"].str.split().str.len()
        print(f"[summaries] {split}: saved; summary length words median {lens.median():.0f}, max {lens.max():.0f}")


if __name__ == "__main__":
    main()
