#!/bin/bash
#SBATCH --job-name=rnnt-data
#SBATCH --account=proj_1821
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:12:00
#SBATCH --output=prep-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./env.sh
test -x "$ROOT/env/bin/python"
test -f "$SPEECH_ROOT/scripts/tokenizers/process_asr_text_tokenizer.py"
python "$ROOT/prepare_librispeech.py" --root "$HOME/codec-rnnt/librispeech-smoke" --output "$ROOT/data"

# Check whether the installed audio backend opens actual dataset audio.
python - <<'PY'
import json
from pathlib import Path
import soundfile as sf
for manifest in ("train.jsonl", "val.jsonl"):
    entry = json.loads((Path("data") / manifest).open().readline())
    samples, sr = sf.read(entry["audio_filepath"], frames=1600)
    assert sr == 16000 and len(samples) > 0
    print("Audio OK:", entry["audio_filepath"])
PY

mkdir -p "$ROOT/data/tokenizer"
python "$SPEECH_ROOT/scripts/tokenizers/process_asr_text_tokenizer.py" \
    --manifest="$ROOT/data/train.jsonl" \
    --data_root="$ROOT/data/tokenizer" \
    --vocab_size=1024 --tokenizer=spe --spe_type=bpe --spe_character_coverage=1.0 --log

mapfile -t models < <(find "$ROOT/data/tokenizer" -type f -name tokenizer.model | sort)
if [[ ${#models[@]} != 1 ]]; then
    echo "Expected exactly one tokenizer.model; found ${#models[@]}." >&2; exit 1
fi
dirname -- "${models[0]}" > "$ROOT/data/tokenizer_dir.txt"
echo "DATA OK. Next: sbatch hse_rnnt.sbatch"
