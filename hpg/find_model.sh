#!/bin/bash
# List Hugging Face-format Llama 8B Instruct folders in UFRC's shared model space.
# vLLM and transformers need HF format: config.json + tokenizer files + *.safetensors.
# (Meta's original consolidated.*.pth checkpoints won't load directly.)
#   bash hpg/find_model.sh [/data/ai/models/nlp/llama]
ROOT="${1:-/data/ai/models/nlp/llama}"
echo "Searching $ROOT for HF-format 8B Instruct models ..."
find "$ROOT" -maxdepth 6 -name config.json 2>/dev/null | while read -r cfg; do
  d=$(dirname "$cfg")
  case "${d,,}" in *8b*) ;; *) continue ;; esac
  case "${d,,}" in *instruct*|*chat*) ;; *) continue ;; esac
  st=$(ls "$d"/*.safetensors 2>/dev/null | wc -l)
  tok=$( [ -f "$d/tokenizer.json" ] || [ -f "$d/tokenizer.model" ] && echo yes || echo no)
  ctx=$(python3 -c "import json;c=json.load(open('$cfg'));print(c.get('max_position_embeddings'), c.get('rope_scaling',{}) and c['rope_scaling'].get('rope_type'))" 2>/dev/null)
  echo "  $d  | safetensors: $st | tokenizer: $tok | max_pos, rope: $ctx"
done
echo "Llama 3.1 has max_position_embeddings 131072 with rope_type llama3; Llama 3 has 8192."
echo "Read the README in the model folder, then set MODEL_PATH in hpg/config.sh."
