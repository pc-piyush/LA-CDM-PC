#!/bin/bash
# Only needed if check_env prints "NOTE: tokenizer.eos_token is not <|eot_id|>" (older Llama 3
# Instruct tokenizer configs). Makes a lightweight copy of the read-only shared model on /blue:
# weights are symlinked, only the two small tokenizer config files are copied and edited.
#   bash hpg/fix_tokenizer_eos.sh            # then set MODEL_PATH to the printed folder
set -euo pipefail
source "$(dirname "$0")/config.sh"
SRC="$MODEL_PATH"
DST="/blue/$HPG_ACCOUNT/$HPG_USER/models/$(basename "$SRC")-eot"
mkdir -p "$DST"
for f in "$SRC"/*; do
  b=$(basename "$f")
  case "$b" in tokenizer_config.json|special_tokens_map.json) cp "$f" "$DST/$b" ;; *) ln -sfn "$f" "$DST/$b" ;; esac
done
python3 - "$DST" <<'PY'
import json, os, sys
d = sys.argv[1]
for name in ("tokenizer_config.json", "special_tokens_map.json"):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        continue
    c = json.load(open(p))
    if isinstance(c.get("eos_token"), dict):
        c["eos_token"]["content"] = "<|eot_id|>"
    else:
        c["eos_token"] = "<|eot_id|>"
    json.dump(c, open(p, "w"), indent=2)
    print("edited", p)
PY
echo "Set in hpg/config.sh:  MODEL_PATH=\"$DST\"   and rerun hpg/check_env.sbatch"
