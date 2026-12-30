###evaluate SpyCAT detection on paired clean and synthetic burn-in CT slices

import argparse
import math
import random
import sys
from time import perf_counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from burn_in import BurnInAugmentation

SCORES = ('max_mean_difference', 'max_mean_surprisal')


def available_window_sizes(rows):
    ###windows with both scores present for every cached slice
    if not rows:
        return set()
    prefix = SCORES[0] + '_'
    candidates = {
        int(key[len(prefix) :])
        for key in rows[0]
        if key.startswith(prefix) and key[len(prefix) :].isdigit()
    }
    return {
        size
        for size in candidates
        if all(f'{name}_{size}' in row for row in rows for name in SCORES)
    }


def cached_scores(output_dir, split, compute, sizes):
    ###reuse complete cached scores or atomically replace them after recomputation
    path = output_dir / f'{split}_scores.npy'
    required = list(sizes)
    if path.exists():
        rows = np.load(path, allow_pickle=True).tolist()
        print(f'Scores geladen: {path}')
        available = available_window_sizes(rows)
        missing = set(sizes) - available
        if not missing:
            return rows, True
        ###only scalar scores are cached, so new windows need model inference again
        ###recompute the union to retain existing windows without mixing old/new runs
        required += sorted(available - set(sizes))
        print(
            f'Cache fuer {split}: Fenster {sorted(missing)} fehlen oder sind nicht '
            f'eindeutig zugeordnet (vorhanden: {sorted(available)}). '
            f'Berechne den Split fuer Fenster {required} neu.'
        )
    rows = compute(required)
    missing = set(required) - available_window_sizes(rows)
    if missing:
        raise ValueError(
            f'Berechnung fuer {split} liefert keine vollstaendigen Scores '
            f'fuer Fenster {sorted(missing)}; bisheriger Cache bleibt erhalten.'
        )
    ###replace only after inference and saving succeed; keep the old cache on failure
    with NamedTemporaryFile(
        dir=output_dir, prefix=f'.{split}_scores_', suffix='.tmp', delete=False
    ) as temp:
        temp_path = Path(temp.name)
    try:
        with temp_path.open('wb') as stream:
            np.save(stream, rows)
        temp_path.replace(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    print(f'Scores gespeichert: {path}')
    return rows, False


def window_sizes(args):
    ###return requested window sizes in order, removing duplicates
    sizes = getattr(args, 'mean_window_sizes', None)
    if sizes is None:
        sizes = [getattr(args, 'mean_window_size', 16)]
    ###preserve the requested order while removing duplicate window sizes
    return list(dict.fromkeys(sizes))


def rows_for_window(rows, size):
    ###project shared scores into the existing per-window report/export schema
    if any(f'{name}_{size}' not in row for row in rows for name in SCORES):
        raise ValueError(
            f'Scores fuer Fenster {size} fehlen; verfuegbar: '
            f'{sorted(available_window_sizes(rows))}. Cache neu berechnen.'
        )
    projected_rows = []
    for row in rows:
        projected = {}
        for key, value in row.items():
            if not any(key.startswith(name + '_') for name in SCORES):
                projected[key] = value
        for name in SCORES:
            projected[name] = row[f'{name}_{size}']
        projected_rows.append(projected)
    return projected_rows


def max_window_mean(image, window_size):
    ###return the largest unpadded, stride-one square-window mean per image
    ###use stride one without padding and retain the largest local mean
    import torch.nn.functional as F

    if not isinstance(window_size, int) or not 1 <= window_size <= min(image.shape[-2:]):
        raise ValueError('mean_window_size muss zwischen 1 und der Bildgroesse liegen.')
    means = F.avg_pool2d(image, kernel_size=window_size, stride=1)
    return means.flatten(1).amax(1)


def choose_threshold(positive_scores, sensitivity):
    ###highest threshold with the requested recall, using score >= threshold
    values = np.sort(np.asarray(positive_scores, dtype=np.float64))
    if not len(values) or not np.isfinite(values).all():
        raise ValueError('Calibration needs finite positive validation scores.')
    ###round up the required detections to meet the requested sensitivity
    required = math.ceil(sensitivity * len(values))
    return float(values[len(values) - required])


def metrics(rows, score, threshold):
    ###compute confusion counts and rates; undefined ratios are returned as None
    labels = np.array([int(r['label']) for r in rows], dtype=bool)
    values = np.array([float(r[score]) for r in rows])
    predicted = values >= threshold
    tp = int(np.sum(labels & predicted))
    fn = int(np.sum(labels & ~predicted))
    fp = int(np.sum(~labels & predicted))
    tn = int(np.sum(~labels & ~predicted))

    def ratio(a, b):
        ###divide counts, returning None when the denominator is zero
        return a / b if b else None

    return dict(
        threshold=threshold,
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        sensitivity=ratio(tp, tp + fn),
        false_positive_rate=ratio(fp, fp + tn),
        specificity=ratio(tn, tn + fp),
        precision=ratio(tp, tp + fp),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def calibrate_thresholds(validation_rows, sensitivity):
    ###choose each threshold from positive validation slices only
    thresholds = {}
    for score in SCORES:
        positive_scores = [row[score] for row in validation_rows if row['label'] == 1]
        thresholds[score] = choose_threshold(positive_scores, sensitivity)
    return thresholds


def evaluate_splits(rows_by_split, thresholds):
    ###measure validation and test performance with the same fixed thresholds
    results = {}
    for split, rows in rows_by_split.items():
        results[split] = {}
        for score in SCORES:
            results[split][score] = metrics(rows, score, thresholds[score])
    return results


def patient_seed(seed, relative_path, slice_index):
    ###build a stable seed from the run seed, patient path, and slice index
    ###the same patient, slice, and seed reproduce the same augmentation
    return f'{seed}:{relative_path}:{slice_index}'


class CachedPrefix:
    ###local KV cache for the existing serial correction loop; no model edits

    def __init__(self, net):
        ###initialize the adapter state required by subsequent inference calls
        self.net = net
        self.cache = None

    def __call__(self, tokens, mask=None, **kwargs):
        ###evaluate new tokens while retaining the preceding attention keys and values
        new_tokens = tokens if self.cache is None else tokens[:, -1:]
        logits, self.cache = self.net.forward_cached(new_tokens, cache=self.cache, mask=mask)
        return logits


class ModelAdapter:
    ###version 2 model-specific code: images in, one score per slice out

    def __init__(self, args):
        ###initialize the adapter state required by subsequent inference calls
        import torch
        from model import SliceTransformer

        self.torch = torch
        self.device = args.device
        self.replacement_threshold = args.replacement_threshold
        self.mean_window_size = getattr(args, 'mean_window_size', 16)
        self.mean_window_sizes = window_sizes(args)
        self.fast_eval = getattr(args, 'fast_eval', False)
        torch.manual_seed(args.seed)
        checkpoint = torch.load(args.transformer_checkpoint, map_location='cpu', weights_only=False)
        config = SimpleNamespace(vae_checkpoint=args.vae_checkpoint, num_emb=None)
        self.model = SliceTransformer(config)
        self.model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=True)
        self.model.to(self.device).eval()
        self.epoch = checkpoint.get('next_epoch')

    def score(self, images, neighbors, positions):
        ###run model inference once and return per-image scores for all requested windows
        torch = self.torch
        x = torch.from_numpy(np.stack(images))[:, None].to(self.device)
        xn = torch.from_numpy(np.stack(neighbors))[:, None, None].to(self.device)
        z = (
            torch.tensor([round(p * 31) for p in positions], dtype=torch.long, device=self.device)[
                :, None
            ]
            + self.model.num_emb
        )
        net = self.model.transformer.net
        original_forward = net.forward
        ###keep the exact serial correction rule and reuse earlier keys/values
        try:
            if not self.fast_eval:
                net.forward = CachedPrefix(net)
            with torch.inference_mode():
                reconstruction, corrected, probabilities = self.model.forward_eval(
                    x, xn, z, custom_thrs=self.replacement_threshold, fast_eval=self.fast_eval
                )
                difference_map = (corrected - reconstruction).abs()
                token_surprisal = -probabilities.clamp_min(1e-8).log()
                ###express surprisal windows in image pixels, not latent tokens
                from vae import LATENT_SIZE

                surprisal_map = torch.nn.functional.interpolate(
                    token_surprisal.reshape(-1, 1, LATENT_SIZE, LATENT_SIZE),
                    size=x.shape[-2:],
                    mode='nearest',
                )
                sizes = self.mean_window_sizes
                scores = {}
                for size in sizes:
                    for name, image in zip(SCORES, (difference_map, surprisal_map)):
                        value = max_window_mean(image, size)
                        if size == sizes[0]:
                            scores[name] = value
                        ###also identify single-window scores unambiguously in the cache
                        scores[f'{name}_{size}'] = value
                result = {name: value.cpu().numpy() for name, value in scores.items()}
        finally:
            net.forward = original_forward
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError('Model returned non-finite scores.')
        return result


def make_splits(data_dir, seed):
    ###create reproducible patient-level training, validation, and test splits (70/15/15)
    from sklearn.model_selection import train_test_split

    ###same sorted file list and 70/15/15 split as CTDataModule
    paths = sorted(data_dir.rglob('*_CT_preproc.nii.gz'))
    parents = [p.parent for p in paths]
    if len(set(parents)) != len(parents):
        raise ValueError('Multiple volumes per patient folder: define a patient-level split first.')
    train, remaining = train_test_split(paths, test_size=0.30, random_state=seed)
    test, val = train_test_split(remaining, test_size=0.50, random_state=seed)
    return dict(train=train, validation=val, test=test)


def process_batch(batch, adapter):
    ###evaluate a batch and attach its predictions to the original slice metadata
    ###attach each prediction to the metadata of the corresponding slice
    images = [sample['image'] for sample in batch]
    neighbors = [sample['neighbor'] for sample in batch]
    positions = [sample['position'] for sample in batch]
    scores = adapter.score(images, neighbors, positions)

    rows = []
    for index, sample in enumerate(batch):
        row = sample['info'].copy()
        for name in scores:
            row[name] = float(scores[name][index])
        rows.append(row)
    return rows


def collect_patient_batches(image, patient, split, args, adapter, augmentation, rows, progress):
    ###score paired slices for one patient, keeping the next slice clean
    batch = []
    ###exclude the final target slice because it has no next-slice neighbor
    for index in range(image.shape[2] - 1):
        clean = np.asarray(image.dataobj[:, :, index], dtype=np.float32)
        neighbor = np.asarray(image.dataobj[:, :, index + 1], dtype=np.float32)
        clean = np.clip(clean, 0, 1).copy()
        neighbor = np.clip(neighbor, 0, 1).copy()

        ###reproduce the random text from the patient-specific slice seed
        burn_seed = patient_seed(args.seed, patient, index)
        rng = random.Random(burn_seed)
        for attempt in range(20):
            burn, mask = augmentation.transform(clean, rng=rng)
            if mask.any() and np.any(np.abs(burn - clean) > 1e-6):
                break
        else:
            raise ValueError(f'Kein sichtbarer Burn-in erzeugt: {patient}, Slice {index}')

        ###evaluate both variants while keeping the neighboring slice clean
        for variant, data, label in [('clean', clean, 0), ('burn_in', burn, 1)]:
            info = dict(
                split=split,
                patient=patient,
                slice=index,
                variant=variant,
                label=label,
                burn_seed=burn_seed,
            )
            batch.append(
                dict(
                    image=data, neighbor=neighbor, position=index / (image.shape[2] - 1), info=info
                )
            )
            if len(batch) == args.batch_size:
                rows.extend(process_batch(batch, adapter))
                progress.update(len(batch))
                batch = []

    ###flush the final batch even when it is smaller than the requested size
    if batch:
        rows.extend(process_batch(batch, adapter))
        progress.update(len(batch))


def collect_scores(paths, split, args, adapter, augmentation, patient_timings=None):
    ###evaluate paired clean and burn-in slices and record patient processing times
    import nibabel as nib

    rows = []

    for path in tqdm(paths, desc=f'{split}: Patienten', unit='Patient'):
        started = perf_counter()
        patient = path.relative_to(args.ct_data_dir).as_posix()
        image = nib.load(path)

        ###evaluate each target slice twice: clean and with synthetic burn-in
        with tqdm(
            total=2 * (image.shape[2] - 1),
            desc=f'{split}: {path.parent.name} (sauber + Burn-in)',
            unit='Bild',
            leave=False,
        ) as progress:
            collect_patient_batches(
                image, patient, split, args, adapter, augmentation, rows, progress
            )

        if patient_timings is not None:
            patient_timings.append(
                dict(
                    split=split,
                    patient=patient,
                    slices=image.shape[2] - 1,
                    seconds=perf_counter() - started,
                )
            )

    return rows


def write_report(output_dir, results, patient_timings, total_seconds=0.0):
    ###write the evaluation metrics and available timing information to disk
    ###summarize validation and test performance
    lines = [
        '| split      | score                 |  threshold | sensivity | FP rate |    TP |  FN |   FP |    TN |',
        '| ---------- | --------------------- | ---------: | --------: | ------: | ----: | --: | ---: | ----: |',
    ]
    for split, scores in results.items():
        for name, m in scores.items():
            sensitivity = f'{m["sensitivity"]:.2%}'
            false_positive_rate = f'{m["false_positive_rate"]:.2%}'
            lines.append(
                f'| {split:<10} | {name:<21} | {m["threshold"]:>10.8g} | '
                f'{sensitivity:>9} | {false_positive_rate:>7} | '
                f'{m["tp"]:>5} | {m["fn"]:>3} | {m["fp"]:>4} | {m["tn"]:>5} |'
            )
    mean_seconds = (
        sum(t['seconds'] for t in patient_timings) / len(patient_timings)
        if patient_timings
        else None
    )
    mean_text = f'{mean_seconds:.2f} s/patient' if mean_seconds is not None else 'n/a'
    lines += ['', f'Time: {total_seconds:.2f} s ({total_seconds / 60:.2f} min) Mean: {mean_text}']
    (output_dir / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def parse_args():
    ###read dataset paths, model settings, and evaluation options from the command line
    parser = argparse.ArgumentParser(description='Evaluate SpyCAT detection on paired clean and synthetic burn-in CT slices.')
    parser.add_argument(
        '--ct_data_dir', type=Path, default=Path(r'data/processed')
    )
    parser.add_argument(
        '--vae_checkpoint',
        type=Path,
        default=ROOT / 'results/vae_ct/tensorboard/checkpoints/latest.ckpt',
    )
    parser.add_argument(
        '--transformer_checkpoint',
        type=Path,
        default=ROOT / 'results/transf_ct/lightning_logs/transf_ct/checkpoints/latest.ckpt',
    )
    parser.add_argument(
        '--output_dir',
        type=Path,
        default=ROOT / 'results/burn_in_evaluation_v2',
        help='Basisordner; Ergebnisse unter sensitivity_<target>/window_<size>, Scores im Basisordner.',
    )
    windows = parser.add_mutually_exclusive_group()
    windows.add_argument(
        '--mean_window_size',
        type=int,
        default=16,
        help='Seitenlaenge des quadratischen Mittelwertfensters in Pixeln.',
    )
    windows.add_argument(
        '--mean_window_sizes',
        type=int,
        nargs='+',
        help='Mehrere Fenstergroessen mit gemeinsamer Inferenz, z.B. 1 4 8 16 32.',
    )
    parser.add_argument('--target_sensitivity', type=float, default=0.99)
    parser.add_argument('--replacement_threshold', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument(
        '--fast_eval',
        action='store_true',
        help='Alle Tokens parallel bewerten, statt sequenziell mit korrigiertem Kontext.',
    )
    parser.add_argument(
        '--skip_examples',
        action='store_true',
        help='Nur Scores/Berichte; bei Cache-Treffer keinerlei Modellinferenz.',
    )
    return parser.parse_args()


def main():
    ###run setup, evaluation, and export in their required order
    started = perf_counter()
    args = parse_args()
    if (
        not 0 < args.target_sensitivity <= 1
        or args.batch_size < 1
        or not 0 <= args.replacement_threshold <= 1
    ):
        raise ValueError(
            'Sensitivitaet muss in (0, 1] liegen, Batchgroesse >= 1 und Token-Schwelle in [0, 1].'
        )
    sizes = window_sizes(args)
    if not sizes or any(not 1 <= size <= 512 for size in sizes):
        raise ValueError('mean window sizes muessen zwischen 1 und 512 liegen.')
    output_dirs = {
        size: (
            ROOT / args.output_dir / f'sensitivity_{args.target_sensitivity}' / f'window_{size}'
        ).resolve()
        for size in sizes
    }
    for output_dir in output_dirs.values():
        output_dir.mkdir(parents=True, exist_ok=True)

    ###1. prepare patient splits and lazy model initialization
    splits = make_splits(args.ct_data_dir, args.seed)
    cache_dir = (ROOT / args.output_dir).resolve()
    augmentation = None
    adapter = None

    def load_model():
        ###load the model and augmentation only when inference is actually needed
        nonlocal adapter, augmentation
        if adapter is None:
            augmentation = BurnInAugmentation()
            adapter = ModelAdapter(args)
        return adapter

    patient_timings = []

    def compute_split(split, required_sizes):
        ###compute all required window scores for one patient split
        model = load_model()
        model.mean_window_sizes = required_sizes
        return collect_scores(splits[split], split, args, model, augmentation, patient_timings)

    ###2. evaluate clean and burn-in validation slices
    val, _ = cached_scores(
        cache_dir, 'validation', lambda required: compute_split('validation', required), sizes
    )

    ###3. calibrate thresholds using positive validation slices only
    thresholds = {}
    for size in sizes:
        window_val = rows_for_window(val, size)
        thresholds[size] = calibrate_thresholds(window_val, args.target_sensitivity)
    print('Festgelegte Schwellen:', thresholds)

    ###4. evaluate test patients without changing the thresholds
    test, _ = cached_scores(
        cache_dir, 'test', lambda required: compute_split('test', required), sizes
    )

    ###5. export metrics and example images for each window size
    from export_burn_in_examples import export_examples

    results_by_size = {}
    for size, output_dir in output_dirs.items():
        rows = {
            split: rows_for_window(data, size)
            for split, data in dict(validation=val, test=test).items()
        }
        results = evaluate_splits(rows, thresholds[size])
        results_by_size[size] = results
        write_report(output_dir, results, patient_timings, total_seconds=perf_counter() - started)
        export_args = argparse.Namespace(**vars(args))
        export_args.output_dir = output_dir
        export_args.mean_window_size = size
        if not getattr(args, 'skip_examples', False):
            load_model()
            export_examples(export_args, rows['test'], thresholds[size], adapter, augmentation)
    total_seconds = perf_counter() - started
    for size, output_dir in output_dirs.items():
        write_report(output_dir, results_by_size[size], patient_timings, total_seconds)
        print(f'Fertig: {output_dir / "report.md"}')


if __name__ == '__main__':
    main()
