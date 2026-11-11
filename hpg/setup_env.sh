#!/bin/bash
# ---------------------------------------------------------------------------
# One-time environment setup on HiPerGator for LA-CDM + threshold rewards.
#
#   bash hpg/setup_env.sh            # run on a login node or in a short CPU job (needs internet)
#
# Why not the repo's pyproject pins? LA-CDM pins torch 2.6.0 (CUDA 12.4) and vLLM 0.8.1, which have
# no kernels for HiPerGator's Blackwell GPUs (B200 = sm_100, RTX PRO 6000 = sm_120). This script
# installs the closest stack that does:
#   torch 2.7.0 + CUDA 12.8 (from the PyTorch cu128 index; PyPI's torch 2.7.0 is a CUDA 12.6 build)
#   vLLM 0.9.2  (built against torch 2.7.0 / CUDA 12.8 with Blackwell kernels; the 0.9 series still has
#                the V0 engine LA-CDM's trainer reaches into via VLLM_USE_V1=0 -- V0 removal began in
#                0.10 and finished in 0.11)
#   transformers 4.51.3 (the oldest vLLM 0.9.2 accepts; kept as close as possible to the 4.49 LA-CDM
#                        pins, because TRL 0.15 overrides Trainer internals that later releases changed)
#   TRL 0.15.2, PEFT 0.15.0, accelerate 1.5.2 (the versions LA-CDM was written against)
# This combination is not tested by the LA-CDM authors. hpg/check_env.sbatch and the pilot run are
# the gates. If vLLM's attention backend fails on Blackwell, see VLLM_ATTENTION_BACKEND in config.sh.
# ---------------------------------------------------------------------------
set -euo pipefail
source "$(dirname "$0")/config.sh"
cd "$REPO_DIR"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Keep caches off $HOME (quota)
export UV_CACHE_DIR="${UV_CACHE_DIR:-/blue/$HPG_ACCOUNT/$HPG_USER/.cache/uv}"
export HF_HOME
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"

ENV_DIR="${ENV_DIR:-$REPO_DIR/.venv}"
echo "[setup] creating $ENV_DIR (Python 3.11)"
uv venv --python 3.11 "$ENV_DIR"
# shellcheck disable=SC1091
source "$ENV_DIR/bin/activate"

echo "[setup] torch 2.7.0 + CUDA 12.8"
uv pip install "torch==2.7.0" "torchvision==0.22.0" "torchaudio==2.7.0" \
  --index-url https://download.pytorch.org/whl/cu128

echo "[setup] vLLM, HF stack, LA-CDM deps, threshold-pipeline deps"
uv pip install \
  "vllm==0.9.2" \
  "transformers==4.51.3" "tokenizers>=0.21.1,<0.22" \
  "trl==0.15.2" "peft==0.15.0" "accelerate==1.5.2" "datasets==3.4.1" \
  "hydra-core==1.3.2" "omegaconf==2.3.0" "wandb" \
  "pandas==2.2.3" "scikit-learn==1.6.1" "scipy" "joblib" "pyyaml" "tqdm" "huggingface_hub[cli]" \
  --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

echo "[setup] LA-CDM itself (no dependency changes)"
uv pip install -e . --no-deps

# Verify without touching a GPU (this usually runs on a login node, where there is none:
# anything that initializes CUDA/NVML there fails with "Cannot initialize NVML").
python - <<'PY'
from importlib.metadata import version
import torch
flags = torch._C._cuda_getArchFlags()          # compiled-in GPU archs; needs no GPU
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| compiled for:", flags)
for pkg in ("vllm", "transformers", "trl", "peft", "accelerate"):
    print(f"{pkg} {version(pkg)}")
assert torch.__version__.startswith("2.7.0"), "unexpected torch version"
assert "sm_100" in flags, "this torch build has no B200 (sm_100) kernels"
print("install looks right; the GPU test is hpg/check_env.sbatch (runs on a GPU node)")
PY
cat <<EOF

[setup] done. In hpg/config.sh set:
  ENV_ACTIVATE="source $ENV_DIR/bin/activate"
Next:
  1. Model: bash hpg/find_model.sh   (UFRC's shared copies under /data/ai/models/nlp/llama)
     and set MODEL_PATH in hpg/config.sh to the HF-format 8B Instruct folder.
  2. GPU check: sbatch --account=$HPG_ACCOUNT --partition=$GPU_PARTITION hpg/check_env.sbatch
EOF
