# TASR-PCL

Official implementation of *A Speaker-Aware, Target-Adaptive Hierarchical Inference Framework for Zero-Shot Dialogue Stance Detection*.

TASR-PCL is a zero-shot dialogue stance detection framework for the ZS-CSD benchmark. The released code focuses on the final training and evaluation pipeline and presents the three core modules under a unified naming scheme: `TCBAE`, `SRTE`, and `ACSR`.

## Highlights

- Clean English documentation for training, evaluation, and output management
- Unified module naming across code, configuration, and docs
- Structured experiment outputs with automatic metric export
- Ready-to-run layout for the `py39-cu128` Micromamba environment

## Model Overview

`TASR-PCL` combines three task-specific modules with a prototypical contrastive learning objective:

- `TCBAE` (`Target-Conditioned Bidirectional Alignment Encoder`) injects target-aware alignment before dialogue-level reasoning.
- `SRTE` (`Speaker-Relation Topology Encoder`) refines dialogue states with speaker-aware relation topology propagation.
- `ACSR` (`Anchor-Calibrated Statistical Readout`) builds the final stance representation from an anchor-centered statistical summary.

## Repository Layout

```text
TASR-PCL/
├── main.py
├── requirements.txt
├── OUTPUTS_USAGE.md
├── src/
│   ├── acsr.py
│   ├── common.py
│   ├── config.yaml
│   ├── model.py
│   ├── preprocess.py
│   ├── srte.py
│   └── tcbae.py
└── tools/
    ├── evaluate_predictions.py
    ├── output_manager.py
    └── run_with_outputs.py
```

## Environment

This release was prepared for the Micromamba environment `py39-cu128`.

```bash
micromamba activate py39-cu128
cd /home/qaq/StanceDetection/TASR-PCL
pip install -r requirements.txt
```

## Dataset Layout

The code expects the ZS-CSD dataset to be placed at:

```text
../Dataset/zs-csd/
├── train_data.json
├── dev_data.json
└── test_data.json
```

You can change these paths in [src/config.yaml](/home/qaq/StanceDetection/TASR-PCL/src/config.yaml).

## Training

To train the model with the default configuration:

```bash
micromamba activate py39-cu128
cd /home/qaq/StanceDetection/TASR-PCL
python main.py --bert_dir hfl/chinese-roberta-wwm-ext
```

To run with structured outputs:

```bash
python tools/run_with_outputs.py \
  --exp_name TASR-PCL \
  --bert_dir hfl/chinese-roberta-wwm-ext \
  --seed 1234
```

## Evaluation

When `tools/run_with_outputs.py` finishes a run, it automatically evaluates the generated prediction file and stores the metric summary under `metrics/`.

You can also evaluate a prediction file manually:

```bash
python tools/evaluate_predictions.py \
  --pred_csv ../outputs/TASR-PCL/<run_id>/predictions/1234.csv \
  --data_json ../Dataset/zs-csd/test_data.json
```

## Output Management

The structured output wrapper creates a run directory with checkpoints, logs, predictions, metrics, metadata, and a source snapshot. See [OUTPUTS_USAGE.md](/home/qaq/StanceDetection/TASR-PCL/OUTPUTS_USAGE.md) for details.

## Notes

- The dataset prompt template remains in Chinese because the underlying benchmark is Chinese.
- The default encoder is `hfl/chinese-roberta-wwm-ext`.
- The final model class is `TASRPCLModel` in [src/model.py](/home/qaq/StanceDetection/TASR-PCL/src/model.py).

## License

This release is distributed under the MIT License. See [LICENSE](/home/qaq/StanceDetection/TASR-PCL/LICENSE).
