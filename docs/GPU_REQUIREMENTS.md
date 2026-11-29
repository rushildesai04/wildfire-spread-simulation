# GPU requirements and data shape (scale-up training)

Written 2026-11-29 so the scale-up training can be checked against other machines (e.g. the
NYU CIMS CUDA machines). Numbers are measured on the NYU HPC cloud cluster unless marked
*estimate*. Run state and resume steps: `docs/HPC_STATUS.md`.

## Software

- Python >= 3.11, PyTorch `>=2.4,<3` (runs used `torch 2.14.1+cu130`); env via `uv`
  (`scripts/hpc/setup.sh` builds `.venv`, runs the offline tests, fetches Prithvi weights).
- Cluster driver: NVIDIA 610.43, CUDA 13.3. Any CUDA build of torch matching the machine's
  driver should work; nothing uses custom CUDA kernels.
- `device: auto` in every TrainConfig: CUDA if available, else CPU. Learned-model inference
  and evaluation run on CPU.

## GPU used so far

- NVIDIA A100-SXM4-40GB (`c12m85-a100-1`: 1 GPU, 12 CPUs, 85 GB host RAM). Jobs request
  `--cpus-per-task=12 --mem=80G --gres=gpu:1`.
- The models are small (below), so 40 GB is far more than needed. *Estimate*: peak GPU
  memory of a few GB (U-Net batch 8 x 128 x 128 x <=114 channels; JEPA ViT-S-like, batch 16,
  256 tokens). Not measured; a 16-24 GB card (L4, A10, RTX 3090/4090, V100 32 GB) should be
  enough. Check with `torch.cuda.max_memory_allocated()` or `nvidia-smi` on the first epoch.
- One GPU per job; no multi-GPU / DDP. Two independent jobs can share a 2-GPU machine
  (`scripts/hpc/gpu_pair.sbatch`).

## Host requirements (the real bottleneck)

- **Disk:** training builds a per-run tensor cache of normalised input stacks as memmaps in
  `data/runs/<split>/<run>/.cache`: **38-57 GB per run while it trains**, deleted when the run
  finishes. Needs fast local or scratch disk; one run at a time needs ~60 GB free on top of
  the data.
  Set `WILDFIRE_CACHE_DIR` to put the caches on another disk (one subdirectory per run,
  `<split>_<run>-<hash>`, only that subdirectory is created/deleted): e.g. data in an NFS
  home and caches on the machine's local `/scratch`.
- **Host RAM:** 80 GB requested; the memmap design keeps resident memory well below that, but
  it has not been tested with less. *Estimate*: 32 GB is probably enough.
- **CPU:** 12 cores used (parallel scene loading, `8565195`); fewer cores make cache builds
  slower, not impossible.
- **Data to copy** (from `/scratch/am16489/wildfire-spread-simulation/data`, ~62 GB):
  `scenes` 52 GB, `features` 9 GB, `models` 0.4 GB (Prithvi weights), `runs` without `.cache`
  0.2 GB (finished models + checkpoints), `predictions` 0.1 GB, `datasets` + `splits` < 3 MB.
  Not needed: `raw` (~110 GB), `archive` (30 GB), `physics_runs` (78 GB, probably not needed
  for training).

## Data shape

- 2,124 scenes from 208 fires (2020-2024, >= 20k acres), one scene per fire-day; 24 h horizon
  target `fire_mask_future_24h`.
- Grid: 60 m resolution, local UTM CRS, about **345 x 345 px** per scene (width 334-348,
  height 335-349; ~0.12 Mpx each, 246 Mpx over all scenes). ~26 MB per scene on disk
  (GeoTIFF layers + `.valid` masks).
- Input layers: optical (Sentinel-2 bands) + optical_scl, elevation, slope, aspect,
  fbfm40 fuels (one-hot), canopy, weather (hourly forecast u/v etc.) + weather_daily,
  goes_fire, active_fire, fire_history.
- Model input tensor `(C, H, W)` float32, normalised on fit scenes only:
  - `tensor_engineered`: C = 90 (`pixel_logistic`, `unet`, `hybrid`, `fusion`)
  - `tensor_optical`: C = 97 (`unet_optical`, `fusion_optical`)
  - + Prithvi PCA (16): C = 107 (`unet_prithvi`)
  - + JEPA PCA: C = 114 (`unet_jepa`, `fusion_jepa`)
- Training samples random 128 x 128 patches: `patches_per_epoch: 1024`, `batch_size: 8`,
  D4 augmentation (`configs/experiment/train_overrides_scale.yaml`).

## Splits (scenes)

| split | train | test | train fires | test fires |
|---|---|---|---|---|
| fire (held-out fire) | 1080 | 636 | 106 | 62 |
| year (test 2023-2024) | 1040 | 688 | 103 | 66 |
| region (test NWCC) | 1418 | 675 | 139 | 66 |

20 % of train fires are held out for validation (`val_fire_fraction: 0.2`).

## Models

- U-Net: `unet_base 32`, `unet_depth 3`, 30 epochs, lr 1e-3; `model.pt` ~8 MB.
- `pixel_logistic`: 15 epochs. Fusion: per-modality encoders + fusion module, same width.
- JEPA encoder (`configs/experiment/jepa.yaml`): patch 8, crop 128, dim 192, depth 6,
  6 heads, predictor 96 x 3, 100 epochs x 512 crops, batch 16; `encoder.pt` ~15 MB.

## Workload remaining

Per split: 7 learned models (`LEARNED` in `scripts/run_experiment.py`) x 5 seeds = 35 runs,
plus JEPA: 5 encoders + `unet_jepa` and `fusion_jepa` x 5 seeds = 15. 50 run dirs per split.

| split | complete | remaining |
|---|---|---|
| fire | 26 | 24 |
| year | 3 | 47 |
| region | 0 | 50 |

Measured A100 time per run (`train_seconds` in `run.json`, includes cache build):
`unet` / `unet_optical` 950-1,450 s, `pixel_logistic` 600-2,600 s, `unet_prithvi` 1,700 s,
`unet_jepa` / `fusion_jepa` 1,200-2,000 s, JEPA encoder 1,000-1,300 s (some first runs took
5,000-10,000 s, likely slow scratch I/O). *Estimate*: ~120 runs x ~0.4 h = **40-60 GPU-h**
on an A100; a slower card (L4/T4) maybe 1.5-3x that.

## Commands

```bash
# per split (fire / year / region) or all:
python scripts/run_experiment.py --steps features train spread --splits fire \
    --seeds 0 1 2 3 4 --train-overrides configs/experiment/train_overrides_scale.yaml
python scripts/run_experiment.py --steps jepa --seeds 0 1 2 3 4 \
    --train-overrides configs/experiment/train_overrides_scale.yaml
```

(Flags mirror the `STEPS` / `SPLITS` / `SEEDS` / `TRAIN_OVERRIDES` env vars of
`scripts/hpc/train.sbatch`; check `python scripts/run_experiment.py --help`.) Every run
resumes from `checkpoint.pt` and finished runs are skipped, so work can be split across
machines by split, as long as `data/runs/<split>` is copied back afterwards for
evaluation (CPU).
