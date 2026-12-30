###evaluate all external CTs with fixed, previously calibrated thresholds
import argparse
from pathlib import Path
from time import perf_counter

from evaluate_burn_in import (
    ROOT, BurnInAugmentation, ModelAdapter, collect_scores, metrics, write_report,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate all external CTs with fixed, previously calibrated thresholds.')
    parser.add_argument('--ct_data_dir', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, default=ROOT / 'results/external_evaluation')
    parser.add_argument('--vae_checkpoint', type=Path,
                        default=ROOT / 'results/vae_ct/tensorboard/checkpoints/latest.ckpt')
    parser.add_argument('--transformer_checkpoint', type=Path,
                        default=ROOT / 'results/transf_ct/lightning_logs/transf_ct/checkpoints/latest.ckpt')
    parser.add_argument('--difference_threshold', type=float, default=.030596)
    parser.add_argument('--difference_window', type=int, default=80)
    parser.add_argument('--surprisal_threshold', type=float, default=2.851905)
    parser.add_argument('--surprisal_window', type=int, default=85)
    parser.add_argument('--replacement_threshold', type=float, default=.001)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--fast_eval', action='store_true',
                        help='Use parallel teacher-forced scoring; must match threshold calibration.')
    parser.add_argument('--skip_examples', action='store_true', help='Skip PNG example export.')
    return parser.parse_args()


def fixed_settings(args):
    import math
    settings = {
        'max_mean_difference': (args.difference_window, args.difference_threshold),
        'max_mean_surprisal': (args.surprisal_window, args.surprisal_threshold),
    }
    if any(not 1 <= size <= 512 or not math.isfinite(threshold)
           for size, threshold in settings.values()):
        raise ValueError('Windows must be in [1, 512] and thresholds must be finite.')
    return settings


def main():
    import json
    import numpy as np
    started = perf_counter()
    args = parse_args()
    settings = fixed_settings(args)
    if args.batch_size < 1 or not 0 <= args.replacement_threshold <= 1:
        raise ValueError('Invalid batch size or replacement threshold.')
    paths = sorted(args.ct_data_dir.rglob('*_CT_preproc.nii.gz'))
    if not paths:
        raise ValueError(f'No preprocessed CT volumes found in {args.ct_data_dir}')
    import nibabel as nib
    for path in paths:
        image = nib.load(path)
        if (len(image.shape) != 3 or image.shape[:2] != (512, 512)
                or image.shape[2] < 2 or nib.aff2axcodes(image.affine) != ('R', 'A', 'S')):
            raise ValueError(f'Expected 512x512 RAS CT with at least two slices: {path}')
    args.mean_window_sizes = list(dict.fromkeys(size for size, _ in settings.values()))
    ###a fresh directory prevents accidental reuse or overwrite of another dataset's scores
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    metadata['score_settings'] = settings
    metadata['volumes'] = [str(path.resolve()) for path in paths]
    (args.output_dir / 'settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    timings = []
    adapter = ModelAdapter(args)
    augmentation = BurnInAugmentation()
    rows = collect_scores(paths, 'external', args, adapter, augmentation, timings)
    np.save(args.output_dir / 'external_scores.npy', rows)
    results = {}
    for name, (size, threshold) in settings.items():
        projected = [{**row, name: row[f'{name}_{size}']} for row in rows]
        results[name] = metrics(projected, name, threshold)
    if not args.skip_examples:
        from export_burn_in_examples import export_examples
        args.score_window_sizes = {name: size for name, (size, _) in settings.items()}
        thresholds = {name: threshold for name, (_, threshold) in settings.items()}
        example_rows = [{**row, **{name: row[f'{name}_{size}']
                                  for name, (size, _) in settings.items()}} for row in rows]
        export_examples(args, example_rows, thresholds, adapter, augmentation)
    write_report(args.output_dir, {'external': results}, timings, perf_counter() - started)
    print(f'Finished: {args.output_dir / "report.md"}')


if __name__ == '__main__':
    main()
