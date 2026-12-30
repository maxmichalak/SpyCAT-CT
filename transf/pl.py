import numpy as np
import random
import torch
import nibabel as nib
import pathlib
import torchmetrics as tom
import tqdm
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

def _checkpoint_config(args):
    ### save simple argument values in the checkpoint
    return {
        key: str(value) if isinstance(value, pathlib.Path) else value
        for key, value in vars(args).items()
    }


def _save_training_checkpoint(path, model, optimizer, next_epoch, args):

    ### full checkpoint for continuing training
    checkpoint = {
        'next_epoch': next_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'python_random_state': random.getstate(),
        'torch_random_state': torch.get_rng_state(),
        'torch_cuda_random_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'config': _checkpoint_config(args),
    }
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def _load_training_checkpoint(path, model, optimizer, device):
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


    if 'python_random_state' in checkpoint:
        random.setstate(checkpoint['python_random_state'])
    if 'torch_random_state' in checkpoint:
        torch.set_rng_state(checkpoint['torch_random_state'].cpu())
    if torch.cuda.is_available() and checkpoint.get('torch_cuda_random_state') is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['torch_cuda_random_state']])

    next_epoch = int(checkpoint.get('next_epoch', 0))
    print(f'Resuming SliceTransformer training at epoch {next_epoch}: {path}')
    return next_epoch


def _model_state_from_checkpoint(checkpoint):
    ### support new full checkpoints and old model-only checkpoints
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        return checkpoint['model_state_dict']
    return checkpoint


def run_train(args, train_data_loader, pred_data_loader, device):


    ### run training loop for the transormer model
    ### tensorboard
    logger = SummaryWriter(log_dir=args.result_dir / 'lightning_logs' / f'transf_{args.seq}')

    from model import SliceTransformer

    transformer = SliceTransformer(args).to(device)

    optim = torch.optim.Adam(transformer.parameters(), lr=args.learning_rate)
    start_idx = 0

    if args.resume_checkpoint is not None:
        start_idx = _load_training_checkpoint(
            args.resume_checkpoint,
            transformer,
            optim,
            device,
        )

    if not 0 <= start_idx <= args.epochs:
        raise ValueError(f'Checkpoint starts at epoch {start_idx}, but epochs is {args.epochs}.')

    checkpoint_directory = pathlib.Path(logger.log_dir) / 'checkpoints'
    latest_checkpoint = checkpoint_directory / 'latest.ckpt'
    next_epoch = start_idx


    ###train loop - epochs
    for idx_epoch in tqdm.tqdm(range(start_idx, args.epochs), desc='TRAIN TRANSF - EPOCH'):
        if idx_epoch != 0 and idx_epoch % 1 == 0:

            ###save checkpoint after each epoch
            path_to_save = checkpoint_directory / f'val_after_epoch_{idx_epoch}.ckpt'
            _save_training_checkpoint(
                path_to_save,
                transformer,
                optim,
                idx_epoch,
                args,
            )


            ### validation 
            if idx_epoch % args.validation_interval == 0:
                run_validation_short(args, idx_epoch, transformer, pred_data_loader, device)

        loss_per_epoch = []
        transformer.train()

        ### training loop - batches
        for idx_batch, (in_data, in_neighbors, z_positions) in enumerate(pbar := tqdm.tqdm(train_data_loader, desc='TRAIN TRANSF - BATCH',leave=False)):
            in_data = in_data.to(device) ### [1, 1, 512, 512]
            in_neighbors = in_neighbors.to(device) ### [1, 1, 1, 512, 512]


            ### [1, 1] -> 512 + 1 metadata tokens
            z_positions = transformer.num_emb + z_positions.to(device)
            ### forward + backward pass
            loss = transformer(in_data, in_neighbors, z_positions)
            loss.backward()

            ### gradient clipping
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), 0.5)

            ### optimizer step
            optim.step()
            optim.zero_grad()

            pbar.set_description('loss {:.4f}'.format(loss.item()))
            loss_per_epoch.append(loss.detach().cpu())

        if loss_per_epoch:
            logger.add_scalar('train/loss', torch.stack(loss_per_epoch).mean(), idx_epoch)
        logger.flush()


        next_epoch = idx_epoch + 1
        _save_training_checkpoint(
            latest_checkpoint,
            transformer,
            optim,
            next_epoch,
            args,
        )

    ### save latest checkpoint
    _save_training_checkpoint(
        latest_checkpoint,
        transformer,
        optim,
        next_epoch,
        args,
    )

    if next_epoch > 0 and next_epoch % args.validation_interval == 0:
        run_validation_short(args, next_epoch, transformer, pred_data_loader, device)

    logger.close()
    return transformer


def run_validation_short(args, idx_epoch, transformer, val_data_loader, device):
    transformer.eval()


    ### only subset 
    validation_subjects = val_data_loader.dataset.subject_boxes[:args.num_validation_subjects]

    for idx_subject, data_dict in enumerate(tqdm.tqdm(validation_subjects, desc='NO REST - BATCH', total=len(validation_subjects))):
        reference_image = nib.load(data_dict['seq'])
        uid_name = str(pathlib.Path(data_dict['seq']).name).replace('_CT_preproc.nii.gz', '')
        uid_parent = str(pathlib.Path(data_dict['seq']).parent.name)

        path_to_save_g =  args.result_dir / 'lightning_logs' / f'transf_{args.seq}' / 'preds' / f'{idx_epoch}' / uid_parent / f'g_{uid_name}.nii.gz'
        path_to_save_o = args.result_dir / 'lightning_logs' / f'transf_{args.seq}' / 'preds' / f'{idx_epoch}' / uid_parent / f'o_{uid_name}.nii.gz'

        path_to_save_g.parent.mkdir(parents=True, exist_ok=True)

        temp_path = path_to_save_g.parent / f'.{uid_name}_generated.tmp'


        ### ct not in RAM but as temp file
        generated_volume = np.memmap(temp_path, mode='w+', dtype=np.float32, shape=reference_image.shape)
        generated_volume[:] = 0

        generated_volume[:, :, -1] = np.asarray(reference_image.dataobj[:, :, -1], dtype=np.float32)

        try:

            
            val_data_loader.dataset.set_global_subject_idx(idx_subject)
            for in_data, in_neighbors, z_positions, slice_indices in tqdm.tqdm(val_data_loader, desc='VALIDATION - BATCH', leave=False):
                in_neighbors = in_neighbors.to(device)
                z_positions = transformer.num_emb + z_positions.to(device)

                out_data_fake = transformer.forward_pred(in_neighbors, z_positions)
                out_data_fake = out_data_fake[:, 0].detach().cpu().numpy()


                for target_slice, predicted_slice in zip(slice_indices.tolist(), out_data_fake):
                    generated_volume[:, :, target_slice] = predicted_slice



            ### save generated volume and reference image
            generated_volume.flush()

            header = reference_image.header.copy()
            header.set_data_dtype(np.float32)
            header.set_slope_inter(1.0, 0.0)
            generated_image = nib.Nifti1Image(generated_volume, reference_image.affine, header=header)
            nib.save(generated_image, path_to_save_g)
            nib.save(reference_image, path_to_save_o)
            del generated_image
        finally:

            generated_volume.flush()
            del generated_volume
            if temp_path.exists():
                temp_path.unlink()

    transformer.train()


def run_validation_large(args, val_data_loader, device):
    ### also create anomaly maps
    from model import SliceTransformer
    from dataset import IMAGE_SIZE
    from vae import LATENT_SIZE

    transformer = SliceTransformer(args).to(device)

    checkpoint = torch.load(args.transformer_checkpoint, map_location=device)
    transformer.load_state_dict(_model_state_from_checkpoint(checkpoint))
    transformer.eval()

    saved_maps = []
    for idx_subject, data_dict in enumerate(tqdm.tqdm(val_data_loader.dataset.subject_boxes, desc='ANNO MAP - BATCH', total=len(val_data_loader.dataset.subject_boxes))):

        ### load reference image and create output directory
        reference_image = nib.load(data_dict['seq'])
        uid_name = str(pathlib.Path(data_dict['seq']).name).replace('_CT_preproc.nii.gz','')
        uid_parent = str(pathlib.Path(data_dict['seq']).parent.name)
        output_directory = args.result_dir / 'lightning_logs' / f'transf_{args.seq}' / 'anno_map' / uid_parent

        output_directory.mkdir(parents=True, exist_ok=True)


        ### create 2 anomaly maps: difference and surprisal
        difference_path = output_directory / f'{uid_name}_burn_in_difference.nii.gz'
        surprisal_path = output_directory / f'{uid_name}_burn_in_surprisal.nii.gz'
        difference_temp_path = output_directory / f'.{uid_name}_difference.tmp'
        surprisal_temp_path = output_directory / f'.{uid_name}_surprisal.tmp'


        difference_volume = np.memmap(
            difference_temp_path,
            mode='w+',
            dtype=np.float32,
            shape=reference_image.shape
        )
        surprisal_volume = np.memmap(
            surprisal_temp_path,
            mode='w+',
            dtype=np.float32,
            shape=reference_image.shape
        )

        difference_volume[:] = np.nan
        surprisal_volume[:] = np.nan

        try:

            val_data_loader.dataset.set_global_subject_idx(idx_subject)
            for in_data, in_neighbors, z_positions, slice_indices in tqdm.tqdm(val_data_loader, desc='VALIDATION - BATCH', leave=False):
                in_data = in_data.to(device)
                in_neighbors = in_neighbors.to(device)
                z_positions = transformer.num_emb + z_positions.to(device)


                ### forward pass -> vae reconstruction (I_p) + reconstruction after replacement of anomalous tokens (C_p) + observed probabilities of the original vae tokens
                out_data_org, out_data_corrected, observed_probabilities = transformer.forward_eval(
                    in_data,
                    in_neighbors,
                    z_positions,
                    custom_thrs=args.replacement_threshold,
                    fast_eval=getattr(args, 'fast_eval', False),
                )


                difference_slices = torch.abs(out_data_corrected - out_data_org)


                ### calculate anomaly maps
                ### difference map: absolute difference between original and corrected reconstruction
                ### surprisal map: negative log of the observed probabilities of the original vae tokens
                token_surprisal = -torch.log(observed_probabilities.clamp_min(1e-8)).view(-1, 1, LATENT_SIZE, LATENT_SIZE)

                surprisal_slices = F.interpolate(token_surprisal, size=(IMAGE_SIZE, IMAGE_SIZE), mode='nearest')

                difference_slices = difference_slices[:, 0].detach().cpu().numpy()

                surprisal_slices = surprisal_slices[:, 0].detach().cpu().numpy()


                for target_slice, difference_slice, surprisal_slice in zip(slice_indices.tolist(), difference_slices, surprisal_slices):
                    difference_volume[:, :, target_slice] = difference_slice
                    surprisal_volume[:, :, target_slice] = surprisal_slice

            difference_volume.flush()
            surprisal_volume.flush()


            difference_header = reference_image.header.copy()
            difference_header.set_data_dtype(np.float32)
            difference_header.set_slope_inter(1.0, 0.0)
            difference_image = nib.Nifti1Image(difference_volume, reference_image.affine, header=difference_header)
            nib.save(difference_image, difference_path)

            surprisal_header = reference_image.header.copy()
            surprisal_header.set_data_dtype(np.float32)
            surprisal_header.set_slope_inter(1.0, 0.0)
            surprisal_image = nib.Nifti1Image(surprisal_volume, reference_image.affine, header=surprisal_header)
            nib.save(surprisal_image, surprisal_path)

            saved_maps.append({
                'ct': data_dict['seq'],
                'difference': difference_path,
                'surprisal': surprisal_path,
            })
            del difference_image
            del surprisal_image
        finally:
            difference_volume.flush()
            surprisal_volume.flush()
            del difference_volume
            del surprisal_volume


            if difference_temp_path.exists():
                difference_temp_path.unlink()
            if surprisal_temp_path.exists():
                surprisal_temp_path.unlink()

    return saved_maps


def calc_scores(score_lst, gt_lst):
    score = torch.as_tensor(score_lst).float()
    ground_truth = torch.as_tensor(gt_lst).long()
    return compute_stats(score, ground_truth)


def compute_stats(score_lst, gt_lst):

    ### calculate optimal threshold for ROC
    threshold_roc = calc_opt_roc_thr(score_lst, gt_lst)
    threshold_roc = max(0, threshold_roc - 1e-6)

    ### compute metrics
    score_accuracy = tom.Accuracy(task='binary',threshold=threshold_roc).to(torch.device('cpu'))
    r_score_accuracy = score_accuracy(score_lst, gt_lst)
    score_accuracy.reset()

    score_auroc = tom.AUROC(task='binary').to(torch.device('cpu'))
    f_score_auroc = score_auroc(score_lst, gt_lst)
    score_auroc.reset()

    score_average_precision = tom.AveragePrecision(task='binary').to(torch.device('cpu'))
    f_score_average_precision = score_average_precision(score_lst, gt_lst)
    score_average_precision.reset()

    score_fbeta = tom.FBetaScore(task='binary', beta=0.5, threshold=threshold_roc).to(torch.device('cpu'))
    r_score_fbeta = score_fbeta(score_lst, gt_lst)
    score_fbeta.reset()

    score_precision = tom.Precision(task='binary', threshold=threshold_roc).to(torch.device('cpu'))
    r_score_precision = score_precision(score_lst, gt_lst)
    score_precision.reset()

    score_recall = tom.Recall(task='binary', threshold=threshold_roc).to(torch.device('cpu'))
    r_score_recall = score_recall(score_lst, gt_lst)
    score_recall.reset()

    score_specificity = tom.Specificity(task='binary', threshold=threshold_roc).to(torch.device('cpu'))
    r_score_specificity = score_specificity(score_lst, gt_lst)
    score_specificity.reset()

    confusion = tom.ConfusionMatrix(task='binary',threshold=threshold_roc).to(torch.device('cpu'))
    r_confusion = confusion(score_lst, gt_lst).numpy().astype(int)
    confusion.reset()

    metric = {
        'r_acc': float(r_score_accuracy),
        'r_precision': float(r_score_precision),
        'r_recall': float(r_score_recall),
        'r_specificity': float(r_score_specificity),
        'r_fbeta': float(r_score_fbeta),
        'auroc': float(f_score_auroc),
        'avprec': float(f_score_average_precision),
        'r_opt_thr': float(threshold_roc),
        'r_tn': float(r_confusion[0][0]),
        'r_fp': float(r_confusion[0][1]),
        'r_fn': float(r_confusion[1][0]),
        'r_tp': float(r_confusion[1][1]),
    }
    return metric


def calc_opt_roc_thr(score_lst, gt_lst):
    score_roc = tom.ROC(task='binary')
    score_roc.update(score_lst, gt_lst)
    fpr, tpr, thresholds = score_roc.compute()
    score_roc.reset()
    optimal_idx = torch.argmax(tpr - fpr)
    optimal_threshold = thresholds[optimal_idx]
    return float(optimal_threshold)
