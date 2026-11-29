"""Stage 3a (GPU): does the patient-state format alone change the diagnosis? Test choice held fixed.

Every patient gets the same revealed tests under every format; only how the results are written
(s0 raw, s1 compressed, s2 + evidence, s3 + estimate and suggestions) changes. The tests are inserted
as scripted "Action: Test" turns in exactly the text layout the environment builds, the hypothesis
agent runs between turns when the experiment uses it, and the model then gives its diagnosis.
If it asks for another test instead, it is told no further tests are available (counted as "nudged").

Evidence sets (--evidence):
    trajectories  each patient's revealed tests from a dump (e.g. a step-600 checkpoint's own choices)
    all           every test in the patient's record (PE, labs, imaging): the full-information ceiling
    none          history only

    python scripts/threshold/s09_fixed_evidence_eval.py --model $MODEL_PATH \
        --adapter outputs/A_fix_s269_st900_r3/checkpoint-600 --evidence trajectories \
        --trajectories evaluation/A_fix_s269_st900_r3/checkpoint-600/trajectories.jsonl \
        --formats s0 s1 s2 s3 --label A_fix_s269_ckpt600

Writes evaluation/fixed_evidence/<label>/:
    summary.psv          per format: accuracy, macro-F1, diagnosed, nudged, prompt tokens, too long
    predictions.jsonl    per patient and format (PATIENT-LEVEL: keep on HiPerGator)
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.environment.environment import Environment, Trajectory, clean_value, match_listed_name, parse_action_lenient  # noqa: E402
from src.threshold.common import NOT_AVAILABLE, write_table  # noqa: E402

NUDGE = "\nObservation: No further tests are available. Provide your diagnosis now.\n\n---\n"


class VLLMShim:
    """What Environment._generate_hypothesis expects from a model, with an optional LoRA adapter."""

    def __init__(self, llm, lora):
        self.llm, self.lora = llm, lora

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        return self.llm.generate(prompts, sampling_params=sampling_params, use_tqdm=use_tqdm, lora_request=self.lora)

    def get_tokenizer(self):
        return self.llm.get_tokenizer()


def evidence_sets(items, mode, traj_path, ds_cfg):
    order = list(ds_cfg.other_tests) + list(ds_cfg.lab_tests) + list(ds_cfg.imaging_tests)
    if mode == "none":
        return {str(it["patient_id"]): [] for it in items}
    if mode == "all":
        return {str(it["patient_id"]): [t.lower() for t in order
                                        if isinstance(it["test_results"].get(t), str) and it["test_results"][t] != NOT_AVAILABLE]
                for it in items}
    out = {}
    with open(traj_path) as f:
        for line in f:
            t = json.loads(line)
            out[str(t["patient_id"])] = [s.lower() for s in t.get("provided_tests") or []]
    return out


def parse_diagnosis(text, diseases):
    parsed = parse_action_lenient(text)
    if parsed is None:
        return "format_error", None
    action, value = clean_value(parsed[0]), clean_value(parsed[1])
    if action == "diagnosis":
        dx = match_listed_name(value, [d.lower() for d in diseases])
        return ("diagnosis", dx) if dx else ("bad_diagnosis", None)
    if action == "test":
        return "test", None
    return "format_error", None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH"))
    ap.add_argument("--adapter", default=None, help="LoRA adapter folder (omit for the base model)")
    ap.add_argument("--experiment", default="la_cdm", choices=["la_cdm", "decision_agent_only"])
    ap.add_argument("--formats", nargs="+", default=["s0", "s1", "s2", "s3"])
    ap.add_argument("--evidence", default="trajectories", choices=["trajectories", "all", "none"])
    ap.add_argument("--trajectories", default=None)
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--params", default="configs/threshold/params.yaml")
    ap.add_argument("--artifacts_dir", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--max_patients", type=int, default=None)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--env_max_length", type=int, default=4096, help="training-time trajectory limit (reported)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.evidence == "trajectories" and not args.trajectories:
        sys.exit("--evidence trajectories needs --trajectories")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from src.dataset.mimic_cdm_dataset import MIMICCDMDataset
    from src.utils.metrics import calculate_classification_metrics

    ds_cfg = OmegaConf.load("configs/dataset/defaults.yaml")
    env_cfg = OmegaConf.load(f"configs/environment/{args.experiment}.yaml")
    ds = MIMICCDMDataset(data_file={"test": ds_cfg.test_data_file, "val": ds_cfg.val_data_file}[args.split],
                         lab_test_mapping_file=ds_cfg.lab_test_mapping_file, lab_tests=ds_cfg.lab_tests,
                         imaging_tests=ds_cfg.imaging_tests, other_tests=ds_cfg.other_tests)
    items = [ds[i] for i in range(len(ds))]
    ev = evidence_sets(items, args.evidence, args.trajectories, ds_cfg)
    items = [it for it in items if str(it["patient_id"]) in ev]
    if args.max_patients:
        items = items[: args.max_patients]
    print(f"[s09] {len(items)} {args.split} patients, evidence={args.evidence}, formats={args.formats}")

    lora, max_rank = None, 16
    if args.adapter:
        with open(os.path.join(args.adapter, "adapter_config.json")) as f:
            max_rank = max(16, int(json.load(f).get("r", 8)))
        lora = LoRARequest("adapter", 1, os.path.abspath(args.adapter))
    llm = LLM(model=args.model, enable_lora=lora is not None, max_lora_rank=max_rank,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.85, seed=args.seed)
    model = VLLMShim(llm, lora)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=256, stop=["Observation:"])
    prompt_tpl = open(env_cfg.prompt_template_file).read()
    hyp_tpl = open(env_cfg.hypothesis_prompt_template_file).read() if env_cfg.generate_hypothesis else None
    test_list = list(ds_cfg.lab_tests) + list(ds_cfg.imaging_tests) + list(ds_cfg.other_tests)
    name_of = {t.lower(): t for t in test_list}

    out_dir = os.path.join("evaluation", "fixed_evidence", args.label)
    os.makedirs(out_dir, exist_ok=True)
    pred_f = open(os.path.join(out_dir, "predictions.jsonl"), "w")
    summary = []
    for fmt in args.formats:
        env = Environment(prompt_template=prompt_tpl, max_length=10 ** 9, max_steps=99,
                          disease_list=list(ds_cfg.disease_list), test_list=test_list,
                          generate_hypothesis=env_cfg.generate_hypothesis, hypothesis_prompt_template=hyp_tpl,
                          generate_confidence_calibration=env_cfg.generate_confidence_calibration,
                          seed=args.seed, lenient_parsing=True, state_format=fmt,
                          state_artifacts_dir=args.artifacts_dir, state_params_file=args.params)
        inputs = env.construct_prompt([dict(it) for it in items])
        trajs = []
        for inp in inputs:
            text = tok.apply_chat_template(inp["prompt"], tokenize=False, add_generation_prompt=True)
            trajs.append(Trajectory(text, inp["test_results"], inp["patient_history"], lenient=True,
                                    patient_id=inp["patient_id"]))
        plans = [ev[str(it["patient_id"])] for it in items]
        # scripted test turns, all patients in lockstep
        for k in range(max((len(p) for p in plans), default=0)):
            active = [(tr, p[k]) for tr, p in zip(trajs, plans) if k < len(p)]
            if env.generate_hypothesis:
                env._generate_hypothesis([tr for tr, _ in active], model, sp, tok)
            for tr, test in active:
                before = list(tr.provided_tests)
                result = tr.get_test_result(test)
                tr.text += f"Thought: I will request the {name_of.get(test, test)}.\nAction: Test\nAction Input: {name_of.get(test, test)}\n"
                tr.text += "\nObservation: " + env.result_text(tr, test, result, before) + "\n\n---\n"
        # final decision (one nudge allowed)
        status = [None] * len(trajs)
        dx = [None] * len(trajs)
        nudged = [False] * len(trajs)
        n_tok = [len(tok(tr.text.replace("{first_hypothesis}", ""),
                         add_special_tokens=False)["input_ids"]) for tr in trajs]
        too_long = [n + 600 > args.max_model_len for n in n_tok]
        for attempt in range(2):
            idx = [i for i in range(len(trajs)) if status[i] in (None, "test") and not too_long[i]]
            if not idx:
                break
            act = [trajs[i] for i in idx]
            if env.generate_hypothesis:
                env._generate_hypothesis(act, model, sp, tok)
            outs = model.generate([tr.text for tr in act], sampling_params=sp, use_tqdm=False)
            for i, tr, o in zip(idx, act, outs):
                text = o.outputs[0].text
                tr.text += text
                status[i], dx[i] = parse_diagnosis(text, ds_cfg.disease_list)
                if status[i] == "test" and attempt == 0:
                    tr.text += NUDGE
                    nudged[i] = True
        labels = [str(it["condition"]).lower() for it in items]
        preds = [d if s == "diagnosis" else None for s, d in zip(status, dx)]
        m = calculate_classification_metrics(preds, labels, [])
        row = {"format": fmt, "evidence": args.evidence, "label": args.label, "patients": len(items),
               "accuracy": m.get("all/accuracy"), "macro_f1": m.get("all/macro_f1"),
               "diagnosed": float(np.mean([p is not None for p in preds])),
               "nudged": float(np.mean(nudged)), "too_long": float(np.mean(too_long)),
               "mean_prompt_tokens": float(np.mean(n_tok)),
               "over_env_max_length": float(np.mean([n > args.env_max_length for n in n_tok])),
               "tests_per_patient": float(np.mean([len(p) for p in plans]))}
        summary.append(row)
        print(f"[s09] {fmt}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        for it, s, d, nu, n in zip(items, status, dx, nudged, n_tok):
            pred_f.write(json.dumps({"format": fmt, "patient_id": str(it["patient_id"]), "condition": str(it["condition"]).lower(),
                                     "diagnosis": d, "status": s, "nudged": nu, "prompt_tokens": n}) + "\n")
    pred_f.close()
    df = pd.DataFrame(summary)
    write_table(df, os.path.join(out_dir, "summary.psv"))
    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"[s09] wrote {out_dir}/ (predictions.jsonl is patient-level: keep it on HiPerGator)")


if __name__ == "__main__":
    main()
