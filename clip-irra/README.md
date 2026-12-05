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
