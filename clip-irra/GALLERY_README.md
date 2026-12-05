# Gallery-aware CLIP + ITC (T-TBPS)

Patch base: `HoangVo-Prog/tbps-reranker`, `main`, commit
`a024b141bf36100ab9666368c28903814f73adc7`.

## Overview

The existing `run_clip.sh`, CLIP encoders/projections, ITC objective, baseline
model checkpoint keys and baseline training path remain unchanged in the
standard (`gallery_components: none`, ITC weight 1) configuration. The only
baseline-path changes are optional ITC weighting, argument parsing, logging
and a vectorized mathematically equivalent AP/INP calculation. Standalone
`test.py` now accepts the same YAML/CLI parser and an explicit checkpoint.

All commands below run from `clip-irra/`. Install the original repository
requirements (including PyTorch, torchvision, PrettyTable, PyYAML,
TensorBoard, easydict, ftfy and tokenizer dependencies). The existing CLIP
builder still requires the OpenAI initialization weights to be available in
its cache (or downloadable), even when loading a baseline checkpoint.

## Architecture and information boundary

Each architecture scores all N images. Inputs are L2-normalized global image
and text embeddings and original cosine scores. Identity labels are used
only by training supervision, episode construction, and metric computation.
A, B, C and D share a single latent state and a single output head:

```
z = original_scores  # raw cosine scores by default (score_norm=none)
H = A(z, V, context) if A else adapter(z)
H = B(H, ...) if B else H
H = C(H, ...) if C else H
H = D(H, ...) if D else H
gallery_scores = z + head(H)
```

No patch/token features are required; embedding dimensions follow the backbone.
No disabled trainable component is instantiated. `none` uses the original
training path, never creates a GalleryModel and never builds a gallery context.
A direct `GalleryScorer` with `none` has zero parameters and returns original
scores unchanged.

| Component | Mechanism | Additional parameters at default width |
|---|---|---:|
| A | Spherical K-means, 10 leave-one-out/group-structure features, MLP | 2,784 |
| B | Global image kNN, 9 edge features, learned null-option aggregation, residual state update | 9,281 |
| C | Query-weighted neighbor support vectors, at most three distinct other-cluster references plus one same-cluster reference, 12 competitive features | 15,393 |
| D | Cluster-balanced global and query-weighted state summaries, four global descriptors, learned gate | 3,265 |
| Unified head | Linear hidden state to one residual score | 33 |

Default incremental parameter counts: A=2,817, AB=12,098, ABC=27,491,
ABCD=30,756. These counts are tested; actual counts are printed at startup.
All 16 subsets of A/B/C/D (including none) are supported. Components always
execute in A,B,C,D order; e.g. `C,A` is canonicalized to `A,C`.

### Standalone adapters (explicit engineering decisions)

- All active configurations use unsupervised spherical clustering. B uses
  same-cluster membership as an edge feature, C uses clusters to select
  competitors, and D uses cluster-balanced statistics. This is shared
  nontrainable context, not activation of A. Only A computes its full
  leave-one-out statistics and alternative-centroid margin.
- Without A, the initial state is `MLP(1 -> width -> hidden)` on the original
  z-score. This is a shared, trainable score-only adapter (2,208 parameters
  with defaults) and cannot by itself add image-pair matching information.
- B alone uses the shared adapter, then learns edge aggregation. B/C need
  a kNN graph. Reciprocal edges are only constructed for B.
- C without B uses a **fixed** affinity softmax over neighbors with a null
  option (`softmax([cosine / support_temperature, 0])`). It does not secretly
  instantiate B; this substitutes for B's learned support weights. C still
  learns its competitive discrimination module.
- D without B or C uses an indicator of missing same-cluster peers in place
  of B's null mass. D still uses the full query-conditioned global cluster
  summaries and trainable reliability gate.
- A singleton cluster has masked leave-one-out quantities, and an empty
  neighborhood/reference set has zero pooled features and null mass 1.
  Cluster counts are clamped to nonempty clusters; repeated vectors may
  collapse empty clusters. Self edges and self references are excluded.
- Chunking and activation checkpointing preserve complete-gallery statistics
  and the complete output vector; they do not independently normalize chunks.
  Non-tied CPU permutation equivariance and chunk equivalence are tested.
  Exact ties in top-k/cluster assignment can be broken by input order, so
  strict equivariance for tied embeddings is not promised.

## Train / evaluate

Baseline (original configuration):

```bash
bash run_clip.sh
# Or:
python train.py --name clip_baseline --dataset_name RSTPReid --loss_names itc \
  --gallery_components none --itc_loss_weight 1 --gallery_loss_weight 0 --root_dir ./data
```

Frozen gallery, any subset (A, B, C, D, A,B, A,B,C, A,B,C,D, A,C, etc.):

```bash
BASE=/absolute/path/to/baseline/best.pth
python train.py --name clip_gallery_AB --dataset_name RSTPReid --root_dir ./data \
  --backbone_checkpoint "$BASE" --gallery_components A,B --freeze_backbone \
  --gallery_train_mode full --itc_loss_weight 0 --gallery_loss_weight 1 \
  --optimizer AdamW --gallery_lr 0.0003 --log_gallery_grad
```

Equivalent YAML defaults (CLI overrides YAML):

```bash
python train.py --config_file gallery_cfg/component_b.yaml \
  --name clip_gallery_B --dataset_name RSTPReid --root_dir ./data \
  --backbone_checkpoint "$BASE"
```

`gallery_cfg/component_{a,b,c,d,ab,abc,abcd}.yaml` all start from the same
baseline when given the same checkpoint. No implicit progressive warm start.
To reuse a *resolved baseline run YAML* as defaults for a gallery experiment,
explicitly override `gallery_components`, `freeze_backbone`, `itc_loss_weight`,
`gallery_loss_weight`, and `backbone_checkpoint`, since a resolved baseline
YAML contains baseline-specific choices.

Frozen episodic training:

```bash
python train.py --name clip_gallery_AB_episode --dataset_name RSTPReid --root_dir ./data \
  --backbone_checkpoint "$BASE" --gallery_components A,B --freeze_backbone \
  --gallery_train_mode episodic --episode_gallery_size 512 --episode_query_batch_size 32 \
  --itc_loss_weight 0 --gallery_loss_weight 1 --optimizer AdamW --log_gallery_grad
```

Joint training (real gradients into both encoders and projections):

```bash
python train.py --name clip_gallery_AB_joint --dataset_name RSTPReid --root_dir ./data \
  --backbone_checkpoint "$BASE" --gallery_components A,B --no_freeze_backbone \
  --gallery_train_mode episodic --itc_loss_weight 1 --gallery_loss_weight 1 \
  --lr 1e-5 --gallery_lr 0.001 --optimizer AdamW --log_gallery_grad
```

Joint full-gallery training is explicitly rejected: the implementation does
not pretend that a detached feature cache is a differentiable full gallery.
Joint training uses FP32 parameters and differentiable current image/text
features. K-means, nearest-neighbor membership, reciprocal indicator and
reference selection are discrete and detached; selected affinity, support
and similarity values are differentiable. The original diagonal symmetric
ITC is computed on the current paired image/text features, only when its
weight is positive. Deterministic evaluation image transforms are used in
both gallery training modes for train–evaluation correspondence, even if
`img_aug` was used for baseline training. Frozen mode requires ITC weight 0.

Full frozen training deduplicates by canonical image path (and validates
image-ID/path/PID consistency), extracts each image once and all captions
once, and builds one source context. Episodes include every batch query's
paired source image (deduplicated), plus uniformly sampled other images up
to the configured size. PID labels create the loss mask but are not passed
into the context/scorer. Episodic training and full evaluation use the same
scoring procedure; episode size/positive composition can differ. An episode
smaller than the unique required images is rejected.

### Shell launchers

```bash
BACKBONE_CHECKPOINT="$BASE" DATASET_NAME=RSTPReid COMPONENTS=B GPU_ID=0 bash run_gallery.sh
BACKBONE_CHECKPOINT="$BASE" DATASET_NAME=RSTPReid GPU_ID=0 bash run_gallery_ablation.sh
BACKBONE_CHECKPOINT="$BASE" COMPONENTS=A,B FREEZE_BACKBONE=false TRAIN_MODE=episodic bash run_gallery.sh
```

Environment options: `BACKBONE_CHECKPOINT` (required), `DATASET_NAME`,
`DATA_ROOT`, `COMPONENTS`, `GPU_ID`, `FREEZE_BACKBONE`, `TRAIN_MODE`,
`ITC_LOSS_WEIGHT`, `GALLERY_LOSS_WEIGHT`, `GALLERY_LR`, `OPTIMIZER`,
`NUM_EPOCH`, `EVAL_PERIOD`, `LOG_GALLERY_GRAD`, `GRAD_PERIOD`,
`EXPERIMENT_NAME`. Additional CLI arguments may follow the script; the last
explicit value wins. Each ablation has its own timestamped output directory.

### Standalone and cross-domain evaluation

```bash
python test.py --config_file /path/to/source/configs.yaml \
  --checkpoint /path/to/source/best.pth --eval_dataset_name ICFG-PEDES \
  --root_dir ./data --gallery_weights 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1
```

The source `dataset_name` and architecture are preserved; target gallery
embeddings, clusters and neighborhoods are built from the target dataset.
Use `--eval_dataset_name` to change the target, not `--dataset_name`. If
omitted, target defaults to the source dataset (or the saved evaluation
dataset). No gradient update in test. All six directed combinations are
supported. With only `--config_file`, the default checkpoint remains
`<saved output_dir>/best.pth`.

```bash
SOURCE_DATASET=RSTPReid CONFIG_FILE=/path/to/source/configs.yaml \
CHECKPOINT=/path/to/source/best.pth DATA_ROOT=./data bash run_cross_domain.sh
```

Gallery training can optionally report a second dataset at evaluation epochs
using `--eval_dataset_name`. **Checkpoint selection still uses the source's
original `val_dataset` split (default test), not target performance, and the
maximum R1 across all configured `gallery_weights` at each epoch.** Save
`best.pth` only when that epoch's maximum exceeds the historical maximum;
R1 ties within an epoch prefer the smaller gallery weight, and ties across
epochs retain the earlier checkpoint. `best_r1`, `best_epoch`,
`best_gallery_weight` and `gallery_selection` are stored in both checkpoints.
`last.pth` always contains the latest trained model, not necessarily the best.
`gallery_select_weight` is deprecated and ignored for checkpoint selection.
On continuation, compatible sweep metadata and the actual historical best
checkpoint are preserved in the new output directory. Legacy fixed-weight
checkpoints, changed split/weights/normalization, or unavailable/mismatched
historical best files reset best tracking with a warning. To avoid test and
cross-domain leakage, select weights/checkpoints on `--val_dataset val`,
then report held-out test results using the selected operating point.

### Continue training

```bash
python train.py --continue --checkpoint /path/to/source/last.pth \
  --config_file /path/to/source/configs.yaml --num_epoch 100 \
  --gallery_lr 0.0002 --log_gallery_grad
```

`--backbone_checkpoint` strictly loads baseline model weights only; no
optimizer or scheduler restore. `--continue` restores the full model,
optimizer, scheduler, completed epoch, best metric and iteration/RNG
states. Configuration changes to active components, architecture dimensions,
source dataset, or freezing are rejected. Explicit LR / decay overrides
apply only to their corresponding optimizer parameter groups; the legacy
scheduler horizon-extension behavior is preserved. No A-to-AB warm start
mode is provided; use backbone initialization to run independent variants.
Only load trusted checkpoint files. Epoch checkpoints are not mid-batch
snapshots; exact cross-hardware bitwise resumption is not guaranteed.

## Loss and evaluation

The original ITC implementation is untouched. Gallery loss is uniform
multi-positive cross-entropy (`-mean log-softmax over positives`). The
default configuration trains the gallery score directly (`gallery`), and
sweeps all 11 fusion weights during evaluation, following ITSELF's separation
of training and evaluation. There is no random fusion training. The optional
`full_fusion` mode deterministically averages multi-positive CE across all
`train_gallery_weights` (default 0,0.1,...,1.0) using one scorer forward;
weight zero contributes no gallery-scorer gradient. `fused` remains available
for a fixed positive training weight. Temperature remains 0.5 for the gallery objective, not the baseline ITC
temperature 0.02. Raw-score training changes the effective logit scale. Old saved
`random_fusion` configs remain readable for evaluation; when continuing training,
explicitly override with `--gallery_loss_mode gallery` (objective changes).
The old `gallery_loss_anchor` argument is deprecated and has no effect.

External score normalization over the full gallery for each query:

- `zscore`: `(x - mean(x)) / max(population_std(x), eps)`
- `minmax`: `(x - min(x)) / max(max(x) - min(x), eps)`
- `l2`: `x / max(norm_2(x), eps)`
- `none`: identity.

Default `score_norm=none`: A–D receive raw original cosine scores, the gallery
loss receives raw gallery logits, and evaluation directly combines scores
`fused=(1-w)*global+w*gallery` without any score-matrix normalization.
The existing residual is retained, so this is equivalent to `global+w*head(H)`.
Unlike ITSELF, the learned gallery score is a scalar residual, not necessarily
a bounded cosine similarity. L2 normalization of image/text embeddings is
unchanged. **w=0 is global only; w=1 is gallery scorer output.**
Endpoints use raw vectors to preserve floating-point ties exactly; w=0 duplicates
the global metrics. Each query batch is scored once and reused at all 11 weights.
Explicit legacy `zscore`, `minmax`, and `l2` modes retain the original internal
z-score and external loss/fusion normalization for old saved configs.
Train new raw runs from the same original backbone checkpoint, not an old
normalized gallery checkpoint; the frozen embedding and context caches can be reused.

ITSELF-style table: `global-t2i`, `global+gallery(0)-t2i`, ...,
`global+gallery(1)-t2i`, with R1/R5/R10/mAP/mINP/rSum at two decimals.
The repository's rank function retains the same CMC/AP/INP formulas but
vectorizes its AP/INP operations. rSum uses unrounded metrics. Gallery
evaluation writes `gallery_metrics.jsonl` in the run/output directory.
The baseline training path logs its single global row. Pure feature CPU
tests can use a text fallback when PrettyTable is unavailable; normal runs
use PrettyTable.

## Cache, gradient monitor, and compute

Persistent `.gallery_cache` uses atomic writes keyed by SHA-256 checkpoint
identity, dataset/split, ordered image path/size/mtime, ordered captions and
PID fingerprints (metadata only), image resize/normalization, tokenizer
vocabulary hash/text length, dimension, backend, device, and relevant
context parameters. Cache objects contain tensors, not IDs fed to scoring.
A new target split or changed preprocessing key creates a new cache. Set
`--gallery_cache_dir ''` to disable disk cache. Full-byte hashing of every
image is not performed: modifying image contents while preserving exact
size and mtime requires manually invalidating cache. A frozen evaluation
cache is also kept in memory across epochs. Joint training never uses a
stale detached cache; joint eval re-encodes each epoch.

`--log_gallery_grad` calls `torch.autograd.grad` on the **unweighted gallery
loss**, with `retain_graph=True` and `allow_unused=True`; it then separately
performs one total-loss backward/optimizer update. Diagnostics are appended to
exactly the same loss record (global step 1 and multiples of `--log_period`).
The compact fields retain raw/weighted gallery L2, total gradient L2, mean/max
absolute gradient and nonnull/zero/missing counts, plus score diagnostics.
Only trainable groups appear in step records; frozen/disabled groups and the
field legend appear once in the training summary. No diagnostic backward is
performed on other steps. All gradient statistics are measured before clipping.
Repeated missing or zero gradients are flagged in the same step record.
`--gallery_grad_log_period` is accepted for legacy CLI/YAML compatibility but
has no independent effect.
A shared output bias has no effect on raw softmax CE or shift-invariant normalization;
empty neighborhoods can intentionally bypass B edge modules. A small initial
head can yield small but useful gradients. No mixed-precision GradScaler is
used in the gallery training path, so diagnostic gradients are not scaled.

K-means and exact kNN are blockwise. Context is seeded; CUDA entry points set
`CUBLAS_WORKSPACE_CONFIG`, and deterministic algorithms are scoped to context
construction. Exact tied selections depend on order; CUDA determinism and
runtime are not verified locally. B/C candidate chunks use non-reentrant
activation checkpointing by default. C materializes neighbor/support and
competitor feature tensors only per candidate chunk. Full-gallery training
still costs roughly O(Q*N*K) relational operations for B, and exact graph
preprocessing O(N^2*D); it may be slow on large train galleries. Tune
query/chunk sizes, or use episodic training after measuring actual GPU usage.

## All added CLI options and defaults

The YAML key is identical to the CLI name without `--`. Values can be
comma-separated strings or YAML lists for component/weight arrays.

| Option | Default |
|---|---|
| `gallery_components` | `none` |
| `eval_dataset_name` | empty (source) |
| `backbone_checkpoint` | empty |
| `freeze_backbone` / `no_freeze_backbone` | auto: true for gallery, false for baseline |
| `gallery_train_mode` | `full` |
| `episode_gallery_size` | 512 |
| `episode_query_batch_size` | 32 |
| `gallery_query_batch_size` | 4 |
| `gallery_eval_query_batch_size` | 4 |
| `gallery_lr` | 0.0003 |
| `gallery_weight_decay` | 0.0001 |
| `itc_loss_weight` | auto: 0 frozen, 1 otherwise |
| `gallery_loss_weight` | auto: 1 gallery, 0 baseline |
| `gallery_temperature` | 0.5 |
| `gallery_loss_mode` | `gallery` |
| `gallery_loss_anchor` | 0.5 (deprecated, unused) |
| `train_gallery_weight` | 0.5 |
| `train_gallery_weights` | 0,0.1,...,1.0 (`full_fusion` only) |
| `gallery_weights` | 0,0.1,...,1.0 |
| `gallery_select_weight` | 0.5 (deprecated, ignored for selection) |
| `score_norm` | `none` (raw scores) |
| `score_eps` | 1e-6 |
| `gallery_num_clusters` | 0 (auto ceil(N/target size)) |
| `gallery_cluster_size` | 64 |
| `gallery_kmeans_iters` | 20 |
| `gallery_neighbors` | 16 (clamped to N-1) |
| `gallery_competitors` | 3 external + 1 same cluster |
| `gallery_support_temperature` | 0.2 (C without B) |
| `gallery_hidden_dim` | 32 |
| `gallery_mlp_width` | 64 |
| `gallery_edge_dim` | 16 |
| `gallery_gate_width` | 32 |
| `gallery_chunk_size` | 256 |
| `gallery_seed` | 1 |
| `gallery_cache_dir` | `.gallery_cache` |
| `gallery_grad_clip` | 1.0 (0 disables clipping; checks still run) |
| `log_gallery_grad` / `no_log_gallery_grad` | false |
| `log_period` | 100 (loss and gradient records) |
| `gallery_grad_log_period` | deprecated; mirrors `log_period` |
| `gallery_activation_checkpoint` / `no_gallery_activation_checkpoint` | true |
| `gallery_device` | `cuda` (or `cpu`; baseline train still uses original CUDA path) |

The existing optimizer option defaults to Adam; the supplied gallery configs
and scripts explicitly choose AdamW. The inherited scheduler requires its
horizon to exceed warmup epochs; use `--warmup_epochs 0 --num_epoch 1` for a
short gallery smoke run. All existing flags retain their baseline meanings.

## Validation and limitations

Run from `clip-irra/`:

```bash
python -m unittest discover -s tests -p 'test*.py' -v
python -m compileall -q model/gallery processor/gallery_pipeline.py utils/gallery_*.py utils/gradient_monitor.py
bash -n run_gallery.sh run_gallery_ablation.sh run_cross_domain.sh
```

The new test suite exercises all 16 component subsets and three gallery
sizes, exact default parameter counts, repeated/constant embeddings,
chunking and permutation, isolated gradients, the actual training step with
frozen and joint mock encoders, weight-zero behavior, metric equivalence,
full fusion sweep/JSONL, unique-image construction, episodes, cache keys,
seed/context rebuilding, strict checkpoint and LR/WD continuation. Real TBPS
benchmark training, actual CLIP model extraction, GPU memory/latency,
CUDA reproducibility, and cross-domain empirical gains have not been
validated in the patch-generation environment. Gallery training is currently
single process / single GPU; DDP baseline training remains untouched.
No claim is made about novelty or retrieval improvement before experiments.
