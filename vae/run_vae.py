import argparse
import logging
import pathlib
import pytorch_lightning as pl 
import torch
from model import EMBEDDING_DIM, NUM_EMBEDDINGS, IMAGE_SIZE ###IMAGE_SIZE = 512 EMBEDDING_DIM = 256 NUM_EMBEDDINGS = 512
logger = logging.getLogger(__name__)

def str2bool(v):

    ###Convert command-line string to boolean (for argparse)
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train VAE model on CT data"
    )
    parser.add_argument("--ct_data_dir", type=str, default=r"data/processed", help="Path to preprocessed CT dataset")
    parser.add_argument("--result_dir", type=str, default=str(pathlib.Path(__file__).resolve().parents[1] / "results" / "vae_ct"), help="Path for checkpoints and validation results")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--num_workers", type=int, default=0, help="Number of worker threads for data loading")
    parser.add_argument('--samples_per_epoch', type=int, default=20_000, help="Samples per training epoch")
    parser.add_argument('--n_cuda', type=int, default=0, help="CUDA device index (default: 0, disables if no GPU)")
    parser.add_argument('--seed', type=int, default=67)
    parser.add_argument('--resume_checkpoint', type=str, default=None, help='Continue training from a checkpoint')
    parser.add_argument('--num_embeddings', '--num_emb', type=int, default=NUM_EMBEDDINGS,
                        help='Number of entries in the VQ codebook')
    parser.set_defaults(
        image_size=IMAGE_SIZE,
        embedding_dim=EMBEDDING_DIM,
    )
    args = parser.parse_args()
    if args.num_embeddings < 1:
        parser.error('--num_embeddings must be positive')
    return args

def run_vae():

    ### main train function
    args = parse_args()
    from pl import run_train


    ###paths
    args.ct_data_dir = pathlib.Path(args.ct_data_dir)
    args.result_dir = pathlib.Path(args.result_dir)
    if args.resume_checkpoint is not None:
        args.resume_checkpoint = pathlib.Path(args.resume_checkpoint)


    ###set seed for reproducibility
    pl.seed_everything(args.seed, workers=True)


    ### setup datasets
    from build_dataset import CTDataModule
    data_module = CTDataModule(args, image_size=args.image_size)
    data_module.setup('fit')


    ### Start training
    device = f'cuda:{args.n_cuda}' if args.n_cuda >= 0 and torch.cuda.is_available() else 'cpu'
    run_train(
        args,
        data_module.train_dataloader(),
        data_module.val_dataloader(),
        device
    )

if __name__ == "__main__":
    run_vae()
