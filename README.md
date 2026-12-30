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
| ![Input](docs/spycat-input.png) | ![VQ-VAE reconstruction](docs/spycat-vq.png) | ![After token correction](docs/spycat-corrected.png) | ![Difference](docs/spycat-difference.png) | ![Surprisal](docs/spycat-surprisal.png) |

The synthetic text near the upper edge was detected by both SpyCAT scores. The text is outlined in magenta, and both green scoring windows overlap it. The difference map shows where the reconstruction changed after token correction.

### Comparison with EasyOCR and the β-VAE

| Input | EasyOCR | β-VAE | SpyCAT difference | SpyCAT surprisal |
|:---:|:---:|:---:|:---:|:---:|
| ![Input, overlay](docs/overlay-input_groundtruth.png) | ![EasyOCR, overlay](docs/overlay-ocr.png) | ![Beta-VAE, overlay](docs/overlay-beta_difference.png) | ![Difference, overlay](docs/overlay-spy_difference.png) | ![Surprisal, overlay](docs/overlay-surprisal.png) |
| ![Input, clean](docs/clean-input_groundtruth.png) | ![EasyOCR, clean](docs/clean-ocr.png) | ![Beta-VAE, clean](docs/clean-beta_difference.png) | ![Difference, clean](docs/clean-spy_difference.png) | ![Surprisal, clean](docs/clean-surprisal.png) |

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

## Usage

The reported rates can be recalculated with `python benchmarks/summary.py` without scans or model weights.

<details>
<summary>Training and evaluation with Python 3.11</summary>

CT volumes in Hounsfield units are expected at `data/raw/<id>/<id>_CT.nii.gz`. The commands below are run from the repository root. CUDA device 0 is used by default for evaluation.

```bash
python -m pip install -r requirements.txt
python preproc/preprocessing.py
python vae/run_vae.py --batch_size 4
python transf/run_transf.py --mode FIT --batch_size 8
python transf/evaluate_burn_in.py --fast_eval --target_sensitivity 1.0 --replacement_threshold 0.003 --mean_window_size 80 --output_dir results/difference
python transf/evaluate_burn_in.py --fast_eval --target_sensitivity 1.0 --replacement_threshold 0.002 --mean_window_size 85 --output_dir results/surprisal
```

The difference score was taken from the first evaluation and the surprisal score from the second. 

</details>

*The comparison panels and enlarged crop are from the master’s thesis. They were generated from NLSTseg scans (Chen et al.) with synthetic text, model outputs and annotations. The original SpyCAT code retains its upstream rights.*
