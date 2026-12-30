import argparse
import logging
import pathlib
import torch
import pytorch_lightning as L
from pl import run_train, run_validation_large
from build_dataset import CTDataModule
from dataset import ValidationPairDataset
from lib_ext import DatasetNLST


logger = logging.getLogger(__name__)


# Helper for boolean argparse arguments
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train Transformer model on CT data'
    )
    parser.add_argument('--ct_data_dir', type=str, default=r'data/processed')
    parser.add_argument( '--inference_dir', type=str, default=r'data/processed')
    parser.add_argument('--result_dir', type=str, default=r'results/transf_ct')
    parser.add_argument('--vae_checkpoint', type=str,default=r'results/vae_ct/tensorboard/checkpoints/latest.ckpt')
    parser.add_argument('--transformer_checkpoint',type=str,default=r'results/transf_ct/lightning_logs/transf_ct/checkpoints/latest.ckpt')
    parser.add_argument('--seq', type=str, default='ct')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--validation_interval', type=int, default=5)
    parser.add_argument('--num_validation_subjects', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--batch_size_eval', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--samples_per_epoch', type=int, default=20_000)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--replacement_threshold', type=float, default=0.001)
    parser.add_argument('--n_cuda', type=int, default=0,help='CUDA device index; CPU is used if CUDA is unavailable')
    parser.add_argument('--num_emb', '--num_embeddings', type=int, default=None,
                        help='Optional codebook size check; inferred from the VQ-VAE checkpoint')
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--resume_checkpoint', type=str, default=None)
    parser.add_argument('--fast_eval', action='store_true', help='Parallel teacher-forced preview for anomaly maps')
    parser.add_argument('--mode', type=str, choices=['FIT', 'VALANDTEST', 'CREATE_ANNO_MAP'], default='FIT')
    return parser.parse_args()


def run_transf():
    args = parse_args()
    args.ct_data_dir = pathlib.Path(args.ct_data_dir)
    args.inference_dir = pathlib.Path(args.inference_dir)
    args.result_dir = pathlib.Path(args.result_dir)
    args.vae_checkpoint = pathlib.Path(args.vae_checkpoint)
    args.transformer_checkpoint = pathlib.Path(args.transformer_checkpoint)
    if args.resume_checkpoint is not None:
        args.resume_checkpoint = pathlib.Path(args.resume_checkpoint)

    L.seed_everything(args.seed, workers=True)

    device = f'cuda:{args.n_cuda}' if args.n_cuda >= 0 and torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')


    ### training + short validation
    if args.mode == 'FIT':
        data_module = CTDataModule(args)
        data_module.setup('fit')
        run_train(args, data_module.train_dataloader(), data_module.val_dataloader(), device)

    ### only val
    elif args.mode == 'VALANDTEST':
        data_module = CTDataModule(args)
        data_module.setup('validate')
        run_validation_large(args, data_module.val_dataloader(),device)

    ### create annotation map from test data
    elif args.mode == 'CREATE_ANNO_MAP':
        patient_records = DatasetNLST(data_dir=args.inference_dir).read()

        dataset_list = []
        for patient_record in patient_records:
            dataset_list.append({
                'seq': str(patient_record['path_to_nii_ct'][0]),
                'seg': None,
                'not_healthy': 0,
                'weight': 1.0,
            })
        dataset_val = ValidationPairDataset(
            dataset_list,
        )
        val_dataloader = torch.utils.data.DataLoader(
            dataset_val,
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
            batch_size=args.batch_size_eval,
            num_workers=0,
        )
        run_validation_large(args, val_dataloader, device)


if __name__ == '__main__':
    run_transf()
