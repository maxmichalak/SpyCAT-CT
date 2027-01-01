# SpyCAT-CT · Detecting burned-in text in chest CT

Patient identifiers can remain visible in CT images after metadata removal. [SpyCAT by Schwarz et al.](https://doi.org/10.64898/2026.09.14.26363006), originally developed for brain MRI, was adapted to detect burned-in text in chest CT slices.

## Adaptations for chest CT

- **Full-slice modeling.** Patch-based inputs were replaced with full 512 × 512 CT slices. Each slice was encoded by a VQ-VAE as a 32 × 32 grid of tokens.
- **Anatomical context.** The causal Transformer was conditioned on the slice immediately above the target and the target’s relative position in the scan.
- **Evaluation.** A synthetic text generator was developed to pair each clean slice with a copy containing an overlay. Two scores were compared. The **difference score** measures how much the reconstruction changes after token correction. The **surprisal score** measures how unexpected the observed tokens are.

## Examples from the NLSTseg test set

### SpyCAT detection

| Input | VQ-VAE reconstruction | After token correction | Difference | Surprisal |
|:---:|:---:|:---:|:---:|:---:|
| <img src="docs/spycat-input.png" width="160" alt="Input"> | <img src="docs/spycat-vq.png" width="160" alt="VQ-VAE reconstruction"> | <img src="docs/spycat-corrected.png" width="160" alt="After token correction"> | <img src="docs/spycat-difference.png" width="160" alt="Difference"> | <img src="docs/spycat-surprisal.png" width="160" alt="Surprisal"> |

The synthetic text near the upper edge was detected by both SpyCAT scores. The text is outlined in magenta, and both green scoring windows overlap it. The difference map shows where the reconstruction changed after token correction.

### Comparison with EasyOCR and the β-VAE

| Input | EasyOCR | β-VAE | SpyCAT difference | SpyCAT surprisal |
|:---:|:---:|:---:|:---:|:---:|
| <img src="docs/overlay-input_groundtruth.png" width="160" alt="Input, overlay"> | <img src="docs/overlay-ocr.png" width="160" alt="EasyOCR, overlay"> | <img src="docs/overlay-beta_difference.png" width="160" alt="Beta-VAE, overlay"> | <img src="docs/overlay-spy_difference.png" width="160" alt="Difference, overlay"> | <img src="docs/overlay-surprisal.png" width="160" alt="Surprisal, overlay"> |
| <img src="docs/clean-input_groundtruth.png" width="160" alt="Input, clean"> | <img src="docs/clean-ocr.png" width="160" alt="EasyOCR, clean"> | <img src="docs/clean-beta_difference.png" width="160" alt="Beta-VAE, clean"> | <img src="docs/clean-spy_difference.png" width="160" alt="Difference, clean"> | <img src="docs/clean-surprisal.png" width="160" alt="Surprisal, clean"> |

**Top row.** The small synthetic text near the lower edge was missed by EasyOCR but detected by the β-VAE and both SpyCAT scores. The reference location is outlined in magenta. Green boxes mark the highest-scoring windows on slices classified as positive.

**Bottom row.** The clean slice was incorrectly flagged by the β-VAE. It was correctly classified by EasyOCR and both SpyCAT scores.

<details>
<summary>Enlarged view of the synthetic text in the first row</summary>

![Magnified synthetic lettering at the lower edge of the CT slice](docs/text-zoom.png)

</details>

## Data and results

[NLSTseg](https://zenodo.org/records/14838349) (Chen et al.) was used for training, validation and testing. The test set comprised 16,066 slice pairs. Decision thresholds for the learned scores were calibrated to achieve 100% sensitivity on the validation set. A fixed decision rule was used for EasyOCR.

| Method | Sensitivity ↑ | False-positive rate ↓ |
|:---|---:|---:|
| [EasyOCR](https://github.com/JaidedAI/EasyOCR) | 79.04% | 26.66% |
| [β-VAE](https://openreview.net/forum?id=Sy2fzU9gl) | 99.98% | 94.98% |
| SpyCAT · difference | 99.96% | **7.54%** |
| SpyCAT · surprisal | **99.99%** | 8.78% |

For external validation, the same thresholds were applied to ten Coronacases scans from the [COVID-19 CT Lung and Infection Segmentation Dataset](https://zenodo.org/records/3757476) (Ma et al.). With the difference score, sensitivity remained at **99.96%**, while the false-positive rate doubled to **15.13%**.

**Limitations.** Only synthetic overlays with clean neighboring slices were evaluated. Performance on genuine identifiers and text repeated across slices remains unknown.

## How to use

### Explore the results

Run this command from the repository root to recalculate sensitivity and false-positive rates from the saved counts. Only Python is required.

```bash
python benchmarks/summary.py
```

### Train and evaluate SpyCAT-CT

CT scans and pretrained weights are not included. The following steps cover training and evaluation on a dataset of CT volumes.

**1. Install dependencies** in a Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
```

**2. Prepare the data.** Place one 3D NIfTI volume in Hounsfield units per patient under `data/raw/`. Each folder name must match the file prefix. Axial slices must be 512 × 512 pixels after reorientation.

```text
data/raw/
├── case001/case001_CT.nii.gz
├── case002/case002_CT.nii.gz
└── ...
```

```bash
python preproc/preprocessing.py
```

Normalized volumes are saved to `data/processed/`. Keep the patient folders unchanged across training and evaluation so the same split is used.

**3. Train the VQ-VAE first, then the Transformer.** The VQ-VAE checkpoint is loaded automatically in the second stage.

```bash
python vae/run_vae.py --batch_size 4
python transf/run_transf.py --mode FIT --batch_size 8
```

**4. Evaluate detection.** Each eligible slice is evaluated with and without synthetic text. The following commands use the two configurations reported above. Evaluation defaults to `cuda:0`. Add `--device cpu` for CPU inference.

```bash
python transf/evaluate_burn_in.py --fast_eval --target_sensitivity 1.0 --replacement_threshold 0.003 --mean_window_size 80 --output_dir results/difference
python transf/evaluate_burn_in.py --fast_eval --target_sensitivity 1.0 --replacement_threshold 0.002 --mean_window_size 85 --output_dir results/surprisal
```

**5. Read the reports.** Both scores are calculated in each run. Use the indicated row for each configuration.

| Score | Report | Row |
|---|---|---|
| Difference | `results/difference/sensitivity_1.0/window_80/report.md` | `max_mean_difference` |
| Surprisal | `results/surprisal/sensitivity_1.0/window_85/report.md` | `max_mean_surprisal` |

Scores are cached. Use a new `--output_dir` when changing the dataset, checkpoints or inference settings.

*The comparison panels and enlarged crop are from the master’s thesis. They were generated from NLSTseg scans (Chen et al.) with synthetic text, model outputs and annotations. The original SpyCAT code retains its upstream rights.*
