# Structured Outputs

This project provides a wrapper that keeps `main.py` unchanged while routing every run to a structured output directory.

## Output Layout

```text
../outputs/
└── TASR-PCL/
    └── 20260426-120000_1234/
        ├── checkpoints/
        ├── logs/
        ├── metrics/
        ├── predictions/
        ├── src_backup/
        ├── visualizations/
        ├── metadata/
        └── config.yaml
```

The default output root is `/home/qaq/StanceDetection/outputs`, which is a sibling of `/home/qaq/StanceDetection/TASR-PCL`.

For compatibility with the training script, a temporary `result/` directory is still created during a run:

```text
result/
└── TASR-PCL_20260426-120000_1234/
    ├── log  -> ../outputs/.../logs
    ├── pred -> ../outputs/.../predictions
    └── save -> ../outputs/.../checkpoints
```

## Run

```bash
micromamba activate py39-cu128
cd /home/qaq/StanceDetection/TASR-PCL
python tools/run_with_outputs.py \
  --exp_name TASR-PCL \
  --bert_dir hfl/chinese-roberta-wwm-ext \
  --seed 1234
```

For a debug run:

```bash
python tools/run_with_outputs.py \
  --exp_name TASR-PCL \
  --bert_dir hfl/chinese-roberta-wwm-ext \
  --seed 1234 \
  --debug true
```

## Recorded Artifacts

- `config.yaml`: resolved run paths, wrapper arguments, forwarded arguments, and the source config
- `metadata/command.txt`: exact training command forwarded to `main.py`
- `metadata/environment.json`: Python, platform, environment, and torch/CUDA snapshot
- `metadata/status.json`: run return code and evaluation summary
- `src_backup/`: copies of the release files used for the run
- `checkpoints/last_checkpoint.pth`: full training state from the last epoch
- `checkpoints/best_checkpoint.pth`: full training state for the best validation epoch
- `checkpoints/best_model.pth`: model weights only for inference or later evaluation

## Dataset Path

Training and evaluation read the dataset directly from `../Dataset/zs-csd`.

## Notes

- The wrapper injects `--time {run_id}` automatically so each run gets a unique directory.
- Evaluation is launched automatically when the prediction CSV is available.
- By default, the temporary compatibility directory under `result/` is removed after the run finishes.
- If you need to inspect that compatibility directory after a run, add `--keep_legacy_result`.
