# CLIP-IRRA (ITC-only)

Independent copy of the original IRRA ITC baseline. No cross-modal transformer,
ID classifier, SDM/CMPM/MLM objectives or masked dataset. CLIP encoders,
projected CLS/EOT features, BPE vocabulary, FP16 conversion, diagonal-positive
ITC, optimizer, scheduler, dataset processing and evaluator are retained.
The legacy reserved mask token is retained solely for tokenizer parity.
The checkpoint namespace remains `base_model.*`.

Default: ViT-B/16, 384x128, stride 16, text length 77, fixed temperature 0.02,
Adam LR 1e-5, bias LR factor 2, weight decay 4e-5, eps 1e-3, random sampling,
image augmentation, batch 64, 60 epochs, cosine LR with five warmup epochs.

Install the root requirements. From repository root:

```bash
DATA_ROOT=../irra/data bash clip-irra/run_baseline.sh
DATASET_NAME=CUHK-PEDES DATA_ROOT=../irra/data bash clip-irra/run_baseline.sh
DATASET_NAME=ICFG-PEDES DATA_ROOT=../irra/data bash clip-irra/run_baseline.sh
DATA_ROOT=../irra/data bash clip-irra/run_baseline.sh --num_epoch 1 --lr-total-epochs 60
```

The launcher changes directory to clip-irra; relative paths resolve there.
Outputs default to clip-irra/logs. The original test-split checkpoint selection
is retained for parity; use `--val_dataset val` for validation-only selection.

```bash
cd clip-irra
python test.py --config_file logs/RSTPReid/<run>/configs.yaml
python -m unittest discover -s tests -v
```

Evaluation is full-gallery cosine similarity, without reranking. No new
ResNet or distributed training behavior is introduced. The smoke tests use
mock encoders and require no pretrained download, GPU or dataset.

## Continue training

From `clip-irra/`:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --continue \
    --checkpoint logs/RSTPReid/<run>/last.pth \
    --config_file logs/RSTPReid/<run>/configs.yaml \
    --num_epoch 60 --batch_size 64 --lr 1e-5
```

CLI flags override the saved YAML, which overrides built-in defaults. Omit
`--lr` to preserve the checkpoint LR schedule exactly; passing it changes the
base LR while preserving optimizer moments. `--num_epoch` is the final epoch,
not the number of additional epochs. The saved LR horizon is retained unless
explicitly changed by `--lr-total-epochs` or exceeded by `--num_epoch` (which
extends the schedule). Changing optimizer type is not supported for resume.
Use `--no-img-aug` to disable augmentation saved as true in YAML.
Relative paths are resolved from the working directory. A new timestamped run
is created, with best selection scoped to that run. `last.pth` is overwritten
each epoch; `best.pth` is saved upon improvement. Older checkpoints can be
resumed from `best.pth`. RNG/sampler states are not restored, so continuation
is not bitwise identical to an uninterrupted run. Use trusted checkpoints only.
