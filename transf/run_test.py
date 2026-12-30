import argparse
import pathlib

import pytorch_lightning as L
import torch

from build_dataset import CTDataModule
from dataset import ValidationPairDataset
from pl import run_validation_large


def parse_args():
    parser = argparse.ArgumentParser(
        description='Test Transformer model on held-out CT patients'
    )
    parser.add_argument('--ct_data_dir', type=str, default=r'data/processed')
    parser.add_argument('--result_dir', type=str, default=r'results/transf_ct')
    parser.add_argument('--vae_checkpoint', type=str, default=r'results/vae_ct/tensorboard/checkpoints/latest.ckpt')
    parser.add_argument('--transformer_checkpoint', type=str, default=r'results/transf_ct/lightning_logs/transf_ct/checkpoints/latest.ckpt')
    parser.add_argument('--seq', type=str, default='ct_test')
    parser.add_argument('--batch_size_eval', type=int, default=1)
    parser.add_argument('--replacement_threshold', type=float, default=0.001)
    parser.add_argument('--n_cuda', type=int, default=0)
    parser.add_argument('--num_emb', '--num_embeddings', type=int, default=None,
                        help='Optional codebook size check; inferred from the VQ-VAE checkpoint')
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--subject_index', type=int, default=0, help='First test patient to process')
    parser.add_argument('--max_subjects', type=int, default=1, help='Number of test patients; use 0 for all')
    parser.add_argument('--fast_eval', action='store_true', help='Parallel teacher-forced preview instead of exact serial correction')
    return parser.parse_args()


def run_test():

    ### get arguments
    args = parse_args()
    args.ct_data_dir = pathlib.Path(args.ct_data_dir)
    args.result_dir = pathlib.Path(args.result_dir)
    args.vae_checkpoint = pathlib.Path(args.vae_checkpoint)
    args.transformer_checkpoint = pathlib.Path(args.transformer_checkpoint)


    L.seed_everything(args.seed, workers=True)


    ### get patients from the held-out test split
    data_module = CTDataModule(args)
    test_patients = data_module.test_no_burn_in
    if not test_patients:
        raise RuntimeError('Test split does not contain any patients.')

    if not 0 <= args.subject_index < len(test_patients):
        raise ValueError(
            f'subject_index must be between 0 and {len(test_patients) - 1}, '
            f'got {args.subject_index}.'
        )

    selected_test_patients = test_patients[args.subject_index:]
    if args.max_subjects > 0:
        selected_test_patients = selected_test_patients[:args.max_subjects]


    ### build test dataset
    dataset_list = []
    for patient_record in selected_test_patients:
        dataset_list.append({
            'seq': str(patient_record['path_to_nii_ct'][0]),
            'seg': None,
            'not_healthy': 0,
            'weight': 1.0,
        })

    dataset_test = ValidationPairDataset(
        dataset_list,
    )
    test_dataloader = torch.utils.data.DataLoader(
        dataset_test,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        batch_size=args.batch_size_eval,
        num_workers=0,
    )


    ### create anomaly maps for all test patients
    device = f'cuda:{args.n_cuda}' if args.n_cuda >= 0 and torch.cuda.is_available() else 'cpu'
    saved_maps = run_validation_large(
        args,
        test_dataloader,
        device,
    )

    print(f'Created anomaly maps for {len(saved_maps)} test patients.')


if __name__ == '__main__':
    run_test()
