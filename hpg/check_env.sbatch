#!/bin/bash
#SBATCH --job-name=lacdm-check-env
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96gb
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
# Gate before any training: does the environment run on this GPU, end to end?
#   sbatch --account=<group> --partition=hpg-b200 hpg/check_env.sbatch
# Checks: torch kernels for this GPU; vLLM V0 engine loads Llama and generates; the trainer's
# V0 weight-sync path exists; one LoRA forward/backward pass in bf16; threshold modules import.
set -euo pipefail
# Find hpg/config.sh whether the job was submitted from the repo folder or from hpg/
for c in "${SLURM_SUBMIT_DIR:-.}/hpg/config.sh" "${SLURM_SUBMIT_DIR:-.}/config.sh"; do
  if [ -f "$c" ]; then source "$c"; break; fi
done
declare -F hpg_setup >/dev/null || { echo "hpg/config.sh not found from ${SLURM_SUBMIT_DIR:-.}: cd to the LA-CDM folder and resubmit" >&2; exit 1; }
hpg_setup
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import os, time, torch
cap = torch.cuda.get_device_capability(0)
arch = f"sm_{cap[0]}{cap[1]}"
print("torch", torch.__version__, "cuda", torch.version.cuda, "| device", torch.cuda.get_device_name(0), arch)
archs = torch.cuda.get_arch_list()
# A GPU can run kernels built for the same major version and a lower-or-equal minor (sm_89 runs sm_86)
compat = [a for a in archs if a.startswith("sm_") and int(a[3:]) // 10 == cap[0] and int(a[3:]) % 10 <= cap[1]]
assert compat, f"torch has no kernels usable on {arch}: {archs}"
mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
if mem_gb < 40:
    print(f"WARNING: this GPU has {mem_gb:.0f} GB. LA-CDM training with an 8B model + vLLM on one GPU needs "
          "~40 GB or more: submit with --partition=hpg-b200 (or hpg-rtx6000). This job continues as a test only.")
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16); (x @ x).sum().item()
print("[1/4] torch matmul OK")

model_path = os.environ["MODEL_PATH"]
import glob, json
assert os.path.isfile(os.path.join(model_path, "config.json")), f"{model_path} is not a Hugging Face-format folder (no config.json); run hpg/find_model.sh"
assert glob.glob(os.path.join(model_path, "*.safetensors")), f"no *.safetensors in {model_path}"
cfg = json.load(open(os.path.join(model_path, "config.json")))
print("model:", model_path, "| arch", cfg.get("architectures"), "| max_position_embeddings", cfg.get("max_position_embeddings"),
      "| rope", (cfg.get("rope_scaling") or {}).get("rope_type"), "| eos_token_id", cfg.get("eos_token_id"))
from vllm import LLM, SamplingParams
t = time.time()
llm = LLM(model=model_path, gpu_memory_utilization=0.35, dtype="bfloat16",
          enable_prefix_caching=True, max_model_len=4096)
out = llm.generate(["Thought: the patient has right lower quadrant pain.\nAction:"],
                   SamplingParams(temperature=1.0, max_tokens=16), use_tqdm=False)
print("[2/4] vLLM generate OK in", round(time.time() - t), "s:", repr(out[0].outputs[0].text))
m = llm.llm_engine.model_executor.driver_worker.model_runner.model   # path the trainer uses
print("[3/4] V0 weight-sync path OK:", type(m).__name__, "| VLLM_USE_V1 =", os.environ.get("VLLM_USE_V1"))

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
tok = AutoTokenizer.from_pretrained(model_path)
hf = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map={"": 0},
                                          attn_implementation="sdpa")
hf.gradient_checkpointing_enable(); hf.enable_input_require_grads()
hf = get_peft_model(hf, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
ids = tok("Diagnosis: appendicitis", return_tensors="pt").to(0)
loss = hf(**ids, labels=ids["input_ids"]).loss; loss.backward()
print("[4/4] LoRA forward/backward OK, loss", round(loss.item(), 3))
eot = tok.convert_tokens_to_ids("<|eot_id|>")
print("tokenizer eos:", repr(tok.eos_token), tok.eos_token_id, "| <|eot_id|> id:", eot)
if tok.eos_token != "<|eot_id|>":
    print("NOTE: tokenizer.eos_token is not <|eot_id|> (older Llama 3 tokenizer configs). LA-CDM appends "
          "eos_token to hypothesis-agent SFT labels; run hpg/fix_tokenizer_eos.sh (see docs, issue 18).")
print("peak GPU memory GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))
PY
python -c "import src.threshold.state_model, src.reward_function.threshold_reward; print('threshold modules import OK')"
echo "check_env: ALL OK"
