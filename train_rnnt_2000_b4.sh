#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source ./env.sh
: "${SLURM_JOB_ID:?Run inside a Slurm GPU allocation}"
test -s "$ROOT/data/train.jsonl"
test -s "$ROOT/data/val.jsonl"
test -s "$ROOT/data/tokenizer_dir.txt"
TOKENIZER="$(cat "$ROOT/data/tokenizer_dir.txt")"
test -s "$TOKENIZER/tokenizer.model"

python - <<'PY'
from importlib.metadata import version
import torch
assert version("nemo-toolkit") == "2.3.2"
assert torch.cuda.is_available(), "CUDA unavailable"
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))
import nemo.collections.asr
print("NeMo ASR import OK")
PY

python "$SPEECH_ROOT/examples/asr/asr_transducer/speech_to_text_rnnt_bpe.py" \
    --config-path="$SPEECH_ROOT/examples/asr/conf/fastconformer" \
    --config-name=fast-conformer_transducer_bpe \
    model.train_ds.manifest_filepath="$ROOT/data/train.jsonl" \
    model.validation_ds.manifest_filepath="$ROOT/data/val.jsonl" \
    model.tokenizer.dir="$TOKENIZER" \
    model.train_ds.batch_size=4 model.validation_ds.batch_size=4 \
    model.train_ds.num_workers=0 model.validation_ds.num_workers=0 \
    model.joint.fused_batch_size=2 \
    model.optim.lr=0.001 model.optim.sched.min_lr=0.00001 model.optim.sched.warmup_steps=100 \
    trainer.devices=1 trainer.num_nodes=1 trainer.accelerator=gpu trainer.precision=32 \
    trainer.max_steps=2000 trainer.val_check_interval=200 +trainer.limit_val_batches=1.0 \
    trainer.log_every_n_steps=50 trainer.num_sanity_val_steps=0 \
    exp_manager.exp_dir="$ROOT/results" exp_manager.name=FastConformer-RNNT-2000-b4 \
    hydra.job.chdir=false
