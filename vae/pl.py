import numpy as np
import random
import torch
import torchio as tio
import pathlib
import tqdm
from matplotlib import pyplot as plt
from torch.utils.tensorboard import SummaryWriter
from model import VQVAE
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _checkpoint_config(args):

    ### save simple argument values in the checkpoint
    return {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
    }


def _save_training_checkpoint(path, model, optimizer, scheduler, next_epoch, args):

    ### full checkpoint for continuing training
    checkpoint = {
        'next_epoch': next_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'python_random_state': random.getstate(),
        'torch_random_state': torch.get_rng_state(),
        'torch_cuda_random_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'config': _checkpoint_config(args),
    }
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def _load_training_checkpoint(path, model, optimizer, scheduler, device):

    ### load new full checkpoints and old model-only checkpoints
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Resume checkpoint does not exist: {path}')

    checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
        model.load_state_dict(checkpoint)
        print(f'Loaded old model-only checkpoint: {path}')
        return 0

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    if 'python_random_state' in checkpoint:
        random.setstate(checkpoint['python_random_state'])
    if 'torch_random_state' in checkpoint:
        torch.set_rng_state(checkpoint['torch_random_state'].cpu())
    if torch.cuda.is_available() and checkpoint.get('torch_cuda_random_state') is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['torch_cuda_random_state']])

    next_epoch = int(checkpoint.get('next_epoch', 0))
    print(f'Resuming VQ-VAE training at epoch {next_epoch}: {path}')
    return next_epoch


###main training loop
def run_train(args, data_loader, val_data_loader, device ):
    logger = SummaryWriter(log_dir=args.result_dir / 'tensorboard')

    vae_model = VQVAE(image_size=args.image_size, embedding_dim=args.embedding_dim,
                      num_embeddings=args.num_embeddings, beta=args.beta).to(device)
    start_idx = 0

    optimizer = torch.optim.Adam(vae_model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.gamma)

    if args.resume_checkpoint is not None:
        start_idx = _load_training_checkpoint(
            args.resume_checkpoint,
            vae_model,
            optimizer,
            scheduler,
            device,
        )

    if not 0 <= start_idx <= args.epochs:
        raise ValueError(f'Checkpoint starts at epoch {start_idx}, but epochs is {args.epochs}.')


    ### val before a new training run
    if start_idx == 0:
        run_validation(args, start_idx, logger, vae_model, val_data_loader, device)

    checkpoint_directory = pathlib.Path(logger.log_dir) / 'checkpoints'
    latest_checkpoint = checkpoint_directory / 'latest.ckpt'
    next_epoch = start_idx

    for idx_epoch in tqdm.tqdm(range(start_idx, args.epochs), desc='TRAIN VAE - EPOCH'):
        if idx_epoch != 0 and idx_epoch % 1 == 0:

            ###save model after epoch
            path_to_save = checkpoint_directory / f'val_after_epoch_{idx_epoch}.ckpt'
            _save_training_checkpoint(
                path_to_save,
                vae_model,
                optimizer,
                scheduler,
                idx_epoch,
                args,
            )
            run_validation(args, idx_epoch, logger, vae_model, val_data_loader, device)


        ###train model
        vae_model.train()
        loss_rec_epoch, loss_vq_epoch, total_loss_epoch, loss_idx = 0, 0, 0, 0
        for idx_batch, batch in enumerate(pbar := tqdm.tqdm(data_loader, desc='TRAIN VAE - BATCH', leave=False)):


            ###delete previous gradients
            optimizer.zero_grad()


            ###input data e.g. [1, 1 , 512, 512]
            in_data = batch['image']
            in_data = in_data.to(device)


            ###forward pass through VAE model
            y, _, vq_loss, _ = vae_model(in_data)  ### reconstruction, quantized_inputs, vq_loss, encoding_inds


            ###loss
            loss = vae_model.loss_function(y, in_data, vq_loss)
            loss_rec_batch = loss['Reconstruction_Loss']
            loss_vq_batch = loss['VQ_Loss']
            total_loss_batch = loss['loss']


            ###backpropagation and optimization
            loss['loss'].backward()
            optimizer.step()


            ### epoch loss
            loss_rec_epoch += loss_rec_batch.item()
            loss_vq_epoch += loss_vq_batch.item()
            total_loss_epoch += total_loss_batch.item()
            loss_idx += 1

            pbar.set_description("rec-loss {:.4f} --- vq {:.4f} --- sum {:.4f}".format(loss_rec_batch.item(), loss_vq_batch.item(), total_loss_batch.item()))


        ### update learning rate
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]


        ###logging
        logger.add_scalar('train/rec', loss_rec_epoch  / loss_idx, idx_epoch)
        logger.add_scalar('train/vq', loss_vq_epoch  / loss_idx, idx_epoch)
        logger.add_scalar('train/sum', total_loss_epoch  / loss_idx, idx_epoch)
        logger.add_scalar('train/lr', lr, idx_epoch)
        logger.flush()

        next_epoch = idx_epoch + 1
        _save_training_checkpoint(
            latest_checkpoint,
            vae_model,
            optimizer,
            scheduler,
            next_epoch,
            args,
        )


    ### save latest model
    _save_training_checkpoint(
        latest_checkpoint,
        vae_model,
        optimizer,
        scheduler,
        next_epoch,
        args,
    )


    ### final validation 
    if next_epoch > 0:
        run_validation(args, next_epoch, logger, vae_model, val_data_loader, device)
    logger.close()


def log_codebook_usage(logger, code_counts, idx_epoch, group_name):


    ###analyze codebook usage
    total_assignments = int(code_counts.sum().item())
    if total_assignments == 0:
        return

    used_codes = int((code_counts > 0).sum().item())
    dead_codes = code_counts.numel() - used_codes
    usage_ratio = used_codes / code_counts.numel()

    probabilities = code_counts.float() / total_assignments
    nonzero_probabilities = probabilities[probabilities > 0]
    entropy = -torch.sum(nonzero_probabilities * torch.log(nonzero_probabilities))
    perplexity = torch.exp(entropy).item()

    most_common_count, most_common_code = torch.max(code_counts, dim=0)
    most_common_fraction = (most_common_count.item() / total_assignments)

    tag_prefix = f'codebook/{group_name}'
    logger.add_scalar(f'{tag_prefix}/used_codes', used_codes, idx_epoch)
    logger.add_scalar(f'{tag_prefix}/dead_codes', dead_codes, idx_epoch)
    logger.add_scalar(f'{tag_prefix}/usage_ratio', usage_ratio, idx_epoch)
    logger.add_scalar(f'{tag_prefix}/perplexity', perplexity, idx_epoch)
    logger.add_scalar(f'{tag_prefix}/most_common_code', most_common_code.item(), idx_epoch)
    logger.add_scalar(f'{tag_prefix}/most_common_fraction', most_common_fraction, idx_epoch)
    logger.add_histogram(f'{tag_prefix}/code_counts', code_counts.float(), idx_epoch)

    tqdm.tqdm.write(
        f'CODEBOOK {group_name}: {used_codes}/{code_counts.numel()} '
        f'codes used, perplexity {perplexity:.1f}, most common '
        f'code {most_common_code.item()} '
        f'({most_common_fraction:.1%})'
    )


def run_validation(args, idx_epoch, logger, vae_model, data_loader, device):


    ####validation loop
    latent_features = []
    burn_in_labels = []

    code_counts_all = torch.zeros(args.num_embeddings, dtype=torch.long)
    code_counts_no_burn_in = torch.zeros(args.num_embeddings, dtype=torch.long)
    code_counts_burn_in = torch.zeros(args.num_embeddings,dtype=torch.long)

    vae_model.eval()
    loss_rec_epoch, loss_vq_epoch, total_loss_epoch, loss_idx = 0, 0, 0, 0


    with torch.no_grad():
        for batch_index, batch in enumerate(tqdm.tqdm(data_loader, desc='VAL VAE', leave=True)):

            ### get input data and burn-in labels
            in_data = batch['image']
            batch_burn_in_labels = batch['burn_in_label']
            batch_images = in_data.to(device)


            ###forward pass through VAE model
            y, quantized_inputs, vq_loss, encoding_inds = vae_model(batch_images)


            ### save 1024 codebook indicies on cpu 
            flat_encoding_inds = (
                encoding_inds
                .detach()
                .cpu()
                .reshape(encoding_inds.shape[0], -1)
            )
            batch_labels_cpu = batch_burn_in_labels.detach().cpu().long()
            code_counts_all += torch.bincount(flat_encoding_inds.reshape(-1),minlength=args.num_embeddings)


            no_burn_in_indices = flat_encoding_inds[batch_labels_cpu == 0]
            if no_burn_in_indices.numel() > 0:
                code_counts_no_burn_in += torch.bincount(no_burn_in_indices.reshape(-1), minlength=args.num_embeddings)


            burn_in_indices = flat_encoding_inds[batch_labels_cpu == 1]
            if burn_in_indices.numel() > 0:
                code_counts_burn_in += torch.bincount(burn_in_indices.reshape(-1), minlength=args.num_embeddings)


            ### Measure val loss
            loss = vae_model.loss_function(y, batch_images, vq_loss)
            loss_rec_batch = loss['Reconstruction_Loss']
            loss_vq_batch = loss['VQ_Loss']
            total_loss_batch = loss['loss']

            loss_rec_epoch += loss_rec_batch.item()
            loss_vq_epoch += loss_vq_batch.item()
            total_loss_epoch += total_loss_batch.item()
            loss_idx += 1


            ### save features for PCA and UMAP visualization
            batch_features = quantized_inputs.flatten(start_dim=1).cpu().detach().sigmoid().numpy()
            latent_features.extend(batch_features)
            burn_in_labels.extend(batch_burn_in_labels.cpu().numpy().tolist())


            for sample_index in range(in_data.shape[0]):


                ###collect information
                patient_id = batch['patient_id'][sample_index]
                slice_index = batch['slice_index'][sample_index].item()
                subject_index = batch['subject_index'][sample_index].item()
                burn_in_label = batch_burn_in_labels[sample_index].item()


                ###path
                output_directory = pathlib.Path(logger.log_dir) / f'{idx_epoch}_cts' / patient_id
                path_to_input = output_directory / f'{burn_in_label}_{subject_index}_{slice_index}_in.nii.gz'
                path_to_output = output_directory / f'{burn_in_label}_{subject_index}_{slice_index}_out.nii.gz'
                output_directory.mkdir(parents=True, exist_ok=True)


                ### save input and output images
                input_tensor = in_data[sample_index].cpu().detach().unsqueeze(-1)
                output_tensor = y[sample_index].cpu().detach().unsqueeze(-1)
                tio.ScalarImage(tensor=input_tensor).save(path_to_input)
                tio.ScalarImage(tensor=output_tensor).save(path_to_output)

    if loss_idx == 0:
        raise RuntimeError('Validation dataset did not return any slices.')


    ###logging
    logger.add_scalar('val/rec', loss_rec_epoch / loss_idx, idx_epoch)
    logger.add_scalar('val/vq', loss_vq_epoch / loss_idx, idx_epoch)
    logger.add_scalar('val/sum', total_loss_epoch / loss_idx, idx_epoch)

    log_codebook_usage(logger, code_counts_all, idx_epoch, 'all')
    log_codebook_usage(logger, code_counts_no_burn_in, idx_epoch, 'no_burn_in')
    log_codebook_usage(logger, code_counts_burn_in, idx_epoch, 'burn_in')


    latent_features = np.asarray(latent_features)
    burn_in_labels = np.asarray(burn_in_labels)


    ### PCA and UMAP visualization of latent features
    if latent_features.shape[0] >= 2 and np.unique(burn_in_labels).shape[0] == 2:


        clf_pca = PCA(n_components=2, random_state=42)
        x_pca = clf_pca.fit_transform(latent_features)


        ###red = no burn-in, blue = burn-in
        fig, ax = plt.subplots()
        ax.scatter(x_pca[:, 0][burn_in_labels == 0], x_pca[:, 1][burn_in_labels == 0], c='r', label='no burn-in')
        ax.scatter(x_pca[:, 0][burn_in_labels == 1], x_pca[:, 1][burn_in_labels == 1], c='b', label='burn-in')
        ax.legend()
        path_to_save = pathlib.Path(logger.log_dir) / 'pca' / f'{idx_epoch}_burn_in.png'
        path_to_save.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(path_to_save))
        plt.close('all')

        if latent_features.shape[0] >= 3:
            import umap
            clf_umap = umap.UMAP(n_neighbors=min(15, latent_features.shape[0] - 1), random_state=42)
            x_umap = clf_umap.fit_transform(latent_features)


            ###red = no burn-in, blue = burn-in
            fig, ax = plt.subplots()
            ax.scatter(x_umap[:, 0][burn_in_labels == 0], x_umap[:, 1][burn_in_labels == 0], c='r', label='no burn-in')
            ax.scatter(x_umap[:, 0][burn_in_labels == 1], x_umap[:, 1][burn_in_labels == 1], c='b', label='burn-in')
            ax.legend()
            path_to_save = pathlib.Path(logger.log_dir) / 'umap' / f'{idx_epoch}_burn_in.png'
            path_to_save.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(str(path_to_save))
            plt.close('all')

    logger.flush()
    vae_model.train()
