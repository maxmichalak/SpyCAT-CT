import random
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tqdm import tqdm
from evaluate_burn_in import CachedPrefix, SCORES


def reconstruct_example(config, row, augmentation, model):
    ###reproduce the saved input and compute reconstruction, correction, and surprisal maps
    index = int(row['slice'])
    volume = nib.load(Path(config.ct_data_dir) / row['patient'])
    clean = np.clip(np.asarray(volume.dataobj[:, :, index], dtype=np.float32), 0, 1).copy()
    neighbor = np.clip(np.asarray(volume.dataobj[:, :, index + 1], dtype=np.float32), 0, 1).copy()
    data = clean.copy()
    mask = np.zeros_like(clean, dtype=bool)
    if int(row['label']):
        rng = random.Random(row['burn_seed'])
        for attempt in range(20):
            data, mask = augmentation.transform(clean, rng=rng)
            if mask.any() and np.any(np.abs(data - clean) > 1e-6):
                break
        else:
            raise ValueError('Burn-in could not be reproduced.')
    x = torch.from_numpy(data)[None, None].to(config.device)
    xn = torch.from_numpy(neighbor)[None, None, None].to(config.device)
    z = torch.tensor(
        [[model.num_emb + round(index / (volume.shape[2] - 1) * 31)]], device=config.device
    )
    net = model.transformer.net
    original = net.forward
    fast_eval = getattr(config, 'fast_eval', False)
    with torch.inference_mode():
        try:
            if not fast_eval:
                net.forward = CachedPrefix(net)
            ip, cp, probs = model.forward_eval(
                x, xn, z, custom_thrs=config.replacement_threshold, fast_eval=fast_eval
            )
        finally:
            net.forward = original
    ip, cp = [a[0, 0].cpu().numpy() for a in [ip, cp]]
    diff = np.abs(cp - ip)
    surprisal = (-probs.clamp_min(1e-8).log()).reshape(32, 32).cpu().numpy()
    surprisal = np.repeat(np.repeat(surprisal, 16, 0), 16, 1)
    return index, clean, neighbor, data, mask, ip, cp, diff, surprisal


def select_examples(rows, threshold, score='max_mean_surprisal'):
    ###select categories and rank examples using the requested score
    clean = {(r['patient'], r['slice']): r for r in rows if int(r['label']) == 0}
    positives = [r for r in rows if int(r['label']) == 1]
    negatives = list(clean.values())

    def increase(row):
        ###measure the score increase relative to the matching clean slice
        return float(row[score]) - float(clean[row['patient'], row['slice']][score])

    hits = [r for r in positives if float(r[score]) >= threshold]
    missed = [r for r in positives if float(r[score]) < threshold]
    false_alarms = [r for r in negatives if float(r[score]) >= threshold]
    correct_clean = [r for r in negatives if float(r[score]) < threshold]
    groups = [
        (
            'starker_treffer',
            sorted(hits, key=lambda r: (float(r[score]), increase(r)), reverse=True),
            1,
        ),
        ('schwacher_burn_in', sorted(missed, key=lambda r: float(r[score])), 1),
        ('starker_fehlalarm', sorted(false_alarms, key=lambda r: float(r[score]), reverse=True), 1),
        ('klar_sauber', sorted(correct_clean, key=lambda r: float(r[score])), 1),
    ]
    selected = []
    for name, candidates, count in groups:
        ###keep the damaged slice only as a fallback within this score/category
        preferred = [
            r
            for r in candidates
            if not (Path(r['patient']).parent.name == '215002' and int(r['slice']) == 0)
        ]
        candidates = preferred or candidates
        patients = set()
        for row in candidates:
            if row['patient'] in patients:
                continue
            patients.add(row['patient'])
            selected.append(dict(row, category=name))
            if len(patients) == count:
                break
    return selected


def score_region(array, window_size):
    ###top-left array index and mean of the winning stride-1, unpadded window
    if not isinstance(window_size, int) or not 1 <= window_size <= min(array.shape):
        raise ValueError('Invalid mean_window_size for score map.')
    values = torch.as_tensor(np.ascontiguousarray(array), dtype=torch.float32)[None, None]
    means = torch.nn.functional.avg_pool2d(values, window_size, stride=1)[0, 0]
    index = int(means.argmax())
    first, second = divmod(index, means.shape[1])
    return first, second, float(means[first, second])


def mark_score_region(ax, array, window_size):
    ###outline the highest-scoring window on a transposed image plot
    first, second, mean = score_region(array, window_size)
    ###imshow(array.T, origin='lower'): array's first index is displayed on x
    ax.add_patch(
        Rectangle(
            (first - 0.5, second - 0.5),
            window_size,
            window_size,
            fill=False,
            edgecolor='lime',
            linewidth=1.5,
        )
    )
    return mean


def save_overview(path, arrays, row, epoch, device, thresholds, title, mean_window_size):
    ###save a nine-panel overview with fixed color scales and score locations
    clean, neighbor, data = arrays['original'], arrays['neighbor'], arrays['input']
    mask, ip, cp = arrays['mask'], arrays['Ip'], arrays['Cp']
    diff, surprisal = arrays['difference'], arrays['surprisal']
    index = int(row['slice'])
    panels = [
        ('Original ohne Burn-in', clean, 'gray', 1, False),
        (r'$I_n$ – Nachbarslice', neighbor, 'gray', 1, False),
        (
            r'$I_p$ – Eingabe mit Burn-in' if int(row['label']) else r'$I_p$ – saubere Eingabe',
            data,
            'gray',
            1,
            False,
        ),
        (r"$I'_p$ – VAE-Rekonstruktion", ip, 'gray', 1, False),
        (r'$C_p$ – Tokenkorrektur', cp, 'gray', 1, False),
        (r'$|C_p-I_p|$ – Korrektur minus Eingabe', np.abs(cp - data), 'magma', 1.1, False),
        ('Bekannte Burn-in-Maske', mask, 'gray', 1, False),
        (r"$|C_p-I'_p|$ – Differenzscore", diff, 'magma', 1.1, True),
        ('Surprisal', surprisal, 'magma', 18.420681, True),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 15), layout='constrained')
    for ax, (panel_title, array, cmap, vmax, mark) in zip(axes.flat, panels):
        im = ax.imshow(array.T, origin='lower', cmap=cmap, vmin=0, vmax=vmax)
        if mark:
            score_name = 'max_mean_difference' if array is diff else 'max_mean_surprisal'
            size = (
                mean_window_size[score_name]
                if isinstance(mean_window_size, dict)
                else mean_window_size
            )
            mean = mark_score_region(ax, array, size)
            panel_title += f'\nMax-Mean ({size} x {size}): {mean:.4g}'
        ax.set_title(panel_title, fontsize=11)
        ax.axis('off')
        if cmap == 'magma':
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    threshold_text = ' | '.join(f'{name}={float(thresholds[name]):.6g}' for name in SCORES)
    fig.suptitle(
        f'{title} | Epoche {epoch} | {Path(row["patient"]).parent.name} | Slice {index}\n'
        f'Thresholds: {threshold_text}',
        fontsize=11,
    )
    fig.savefig(path, dpi=140)
    plt.close(fig)


def export_examples(config, rows, thresholds, adapter, augmentation):
    ###reproduce selected evaluation examples and save their comparison images
    paths = []
    for score in SCORES:
        paths.extend(export_score_examples(config, rows, thresholds, adapter, augmentation, score))
    return paths


def export_score_examples(config, rows, thresholds, adapter, augmentation, score):
    ###export category examples for one score and return the saved image paths
    windows = getattr(config, 'score_window_sizes', None)
    if windows is None:
        windows = {name: config.mean_window_size for name in SCORES}
    output = config.output_dir / 'examples' / score
    selected = select_examples(rows, thresholds[score], score)
    ###replace this export's images, including categories absent from the new run
    for category in ('starker_treffer', 'schwacher_burn_in', 'starker_fehlalarm', 'klar_sauber'):
        for previous in output.glob(f'[0-9][0-9]_{category}_*_slice*.png'):
            previous.unlink()
    if selected:
        output.mkdir(parents=True, exist_ok=True)
    model = adapter.model
    paths = []
    titles = dict(
        starker_treffer='Starker Burn-in-Treffer',
        schwacher_burn_in='Schwacher / uebersehener Burn-in',
        starker_fehlalarm='Starker Fehlalarm (sauber)',
        klar_sauber='Korrekt als sauber erkannt',
    )
    for number, row in enumerate(tqdm(selected, desc='Bilduebersichten', unit='Beispiel'), 1):
        index, clean, neighbor, data, mask, ip, cp, diff, surprisal = reconstruct_example(
            config, row, augmentation, model
        )
        name = f'{number:02d}_{row["category"]}_{Path(row["patient"]).parent.name}_slice{index}'
        score_map = diff if score == 'max_mean_difference' else surprisal
        reproduced_score = score_region(score_map, windows[score])[2]
        image_path = output / (name + '.png')
        arrays = dict(
            original=clean,
            neighbor=neighbor,
            input=data,
            mask=mask,
            Ip=ip,
            Cp=cp,
            difference=diff,
            surprisal=surprisal,
        )
        save_overview(
            image_path,
            arrays,
            row,
            adapter.epoch,
            config.device,
            thresholds,
            f"{titles[row['category']]} | Auswahl: {score}",
            windows,
        )
        paths.append(image_path)
        print(
            name,
            f'{score} saved / reproduced:',
            row[score],
            reproduced_score,
            flush=True,
        )
    return paths
