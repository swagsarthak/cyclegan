# BDD10K Night-to-Day CycleGAN

This repo now contains an end-to-end CycleGAN pipeline for translating BDD10K night images into day images, cleaning the dataset first, training with official CycleGAN-style components, saving best checkpoints every 5 epochs, generating outputs into `output/`, and computing MSE when paired references exist.

## What the pipeline does

1. Cleans the raw `data/` dump by:
   - verifying images decode correctly
   - filtering exact duplicates within each split
   - extracting illumination features
   - splitting images into `night`, `day`, and `ambiguous`
   - copying the cleaned result into `output/prepared_bdd10k`
2. Trains a CycleGAN with:
   - ResNet generators
   - 70x70 PatchGAN discriminators
   - least-squares GAN loss
   - cycle consistency loss
   - identity loss
   - replay buffers
   - linear learning-rate decay
3. Every epoch:
   - runs validation
4. Every 5 epochs:
   - saves a sample grid
   - saves the single best epoch from that 5-epoch block as `epoch_XXX.pt`
   - updates `best.pt` separately when a new global best appears
5. Uses the configured effectiveness pair in `images/night.jpg` and `images/day.jpg` for paired validation MSE by default
6. Generates translated images under `output/generated/<split>/images`
7. Computes MSE, RMSE, and PSNR if matching reference day images are available

## Important constraint about MSE

BDD10K image translation is naturally an **unpaired** problem. CycleGAN is correct for training on unpaired night/day domains, but pixel-level MSE requires a true paired night/day reference set with matching filenames. Because your local `data/` folder only contains the `7000/1000/2000` BDD10K image split and no paired references, the pipeline will:

- train normally on unpaired night/day domains
- choose the best checkpoint using validation MSE if paired references are provided
- otherwise fall back to an unpaired validation proxy based on cycle and identity reconstruction loss
- skip final paired MSE unless a reference folder exists

If you later add paired references, point `evaluation.paired_reference_root` in `configs/bdd10k_cyclegan.yaml` to a folder shaped like:

```text
paired_reference_root/
  val/
    night/
    day/
```

or:

```text
paired_reference_root/
  night/
  day/
```

with matching filenames between `night/` and `day/`.

## Usage

Prepare the cleaned dataset:

```powershell
python -m cyclegan.pipeline --config configs/bdd10k_cyclegan.yaml --stages prepare
```

Run the full pipeline:

```powershell
python -m cyclegan.pipeline --config configs/bdd10k_cyclegan.yaml --stages prepare train generate
```

Run generation only from an existing checkpoint:

```powershell
python -m cyclegan.pipeline --config configs/bdd10k_cyclegan.yaml --stages generate --checkpoint output/checkpoints/best.pt
```

Evaluate generated images against paired references:

```powershell
python -m cyclegan.pipeline --config configs/bdd10k_cyclegan.yaml --stages evaluate
```

## Output layout

```text
output/
  prepared_bdd10k/
    train/day
    train/night
    train/ambiguous
    val/day
    val/night
    test/day
    test/night
  checkpoints/
    latest.pt
    best.pt
    best_epoch_005.pt
    ...
  samples/
    epoch_005.png
  generated/
    val/
      images/
      comparisons/
      metrics/
    test/
      images/
      comparisons/
      metrics/
  reports/
    dataset_manifest.csv
    prepare_summary.json
    train_history.csv
    train_summary.json
    pipeline_summary.json
```

## Internet references used

- CycleGAN paper: https://arxiv.org/abs/1703.10593
- Official CycleGAN project page and code: https://junyanz.github.io/CycleGAN/ and https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix
- BDD100K dataset page: https://www.vis.xyz/bdd100k/
- BDD issue documenting that metadata/time-of-day is not directly packaged with the 10K image split: https://github.com/bdd100k/bdd100k/issues/34
