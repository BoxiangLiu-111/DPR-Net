import argparse
import csv
import math
import os
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader

import networks
from datasets_underwater import (UnderwaterPairedDataset, collect_pairs,
                                 read_rgb_float)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def truncate_csv_after(path, last_step):
    path = Path(path)
    if not path.exists():
        return
    with path.open('r', newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = [row for row in reader if int(row['iteration']) <= last_step]
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def positions(length, tile, stride):
    if length <= tile:
        return [0]
    result = list(range(0, length - tile + 1, stride))
    if result[-1] != length - tile:
        result.append(length - tile)
    return result


def blend_window(height, width, overlap, device):
    wy = torch.ones(height, device=device, dtype=torch.float32)
    wx = torch.ones(width, device=device, dtype=torch.float32)
    edge_h = min(overlap, max(1, height // 2))
    edge_w = min(overlap, max(1, width // 2))
    if edge_h > 1:
        ramp = torch.linspace(1e-3, 1.0, edge_h, device=device)
        wy[:edge_h], wy[-edge_h:] = ramp, ramp.flip(0)
    if edge_w > 1:
        ramp = torch.linspace(1e-3, 1.0, edge_w, device=device)
        wx[:edge_w], wx[-edge_w:] = ramp, ramp.flip(0)
    return (wy[:, None] * wx[None, :])[None, None]


@torch.no_grad()
def tiled_restore_once(model, image_rgb, device, tile, overlap, use_amp):
    tensor = torch.from_numpy(
        np.ascontiguousarray(image_rgb.transpose(2, 0, 1))
    ).unsqueeze(0).float().to(device).mul(2.0).sub(1.0)
    height, width = tensor.shape[-2:]
    stride = tile - overlap
    output = torch.zeros((1, 3, height, width), device=device,
                         dtype=torch.float32)
    weight_sum = torch.zeros((1, 1, height, width), device=device,
                             dtype=torch.float32)
    for top in positions(height, min(tile, height), stride):
        for left in positions(width, min(tile, width), stride):
            bottom = min(top + tile, height)
            right = min(left + tile, width)
            patch = tensor[:, :, top:bottom, left:right]
            patch_h, patch_w = patch.shape[-2:]
            pad_h = (8 - patch_h % 8) % 8
            pad_w = (8 - patch_w % 8) % 8
            if pad_h or pad_w:
                patch = F.pad(patch, (0, pad_w, 0, pad_h), mode='reflect')
            with torch.cuda.amp.autocast(enabled=use_amp):
                _, _, _, prediction = model(patch, cc=False)
            prediction = prediction[:, :, :patch_h, :patch_w].float()
            window = blend_window(patch_h, patch_w, overlap, device)
            output[:, :, top:bottom, left:right] += prediction * window
            weight_sum[:, :, top:bottom, left:right] += window
    output = output / weight_sum.clamp_min(1e-6)
    return output.add(1.0).mul(0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()


def safe_tiled_restore(model, image_rgb, device, val_opt):
    tile = int(val_opt['tile_size'])
    minimum = int(val_opt.get('min_tile_size', 256))
    overlap = int(val_opt.get('tile_overlap', 128))
    while tile >= minimum:
        actual_overlap = min(overlap, max(0, tile // 4))
        try:
            return tiled_restore_once(
                model, image_rgb, device, tile, actual_overlap,
                bool(val_opt.get('use_amp', True)))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if tile == minimum:
                raise
            next_tile = max(minimum, tile // 2)
            print(f'Validation OOM at tile {tile}; retrying with {next_tile}.')
            tile = next_tile
    raise RuntimeError('No valid validation tile size remains.')


def calculate_metrics(prediction, target):
    prediction = np.rint(np.clip(prediction, 0, 1) * 255).astype(np.uint8)
    target = np.rint(np.clip(target, 0, 1) * 255).astype(np.uint8)
    mse = float(np.mean((prediction.astype(np.float64) -
                         target.astype(np.float64)) ** 2))
    psnr = float('inf') if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)
    ssim = structural_similarity(
        target, prediction, channel_axis=2, data_range=255,
        gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, win_size=11)
    return psnr, float(ssim)


@torch.no_grad()
def validate(model, pairs, device, val_opt):
    model.eval()
    psnr_values, ssim_values = [], []
    scene_ranges = val_opt.get('scene_ranges', {})
    scene_scores = {name: [] for name in scene_ranges}
    for index, (input_path, target_path) in enumerate(pairs, 1):
        input_image = read_rgb_float(input_path)
        target_image = read_rgb_float(target_path)
        if input_image.shape != target_image.shape:
            raise RuntimeError(f'Validation shape mismatch: {input_path.name}')
        prediction = safe_tiled_restore(
            model, input_image, device, val_opt)
        psnr, ssim = calculate_metrics(prediction, target_image)
        psnr_values.append(psnr)
        ssim_values.append(ssim)
        if scene_ranges:
            matches = [name for name, bounds in scene_ranges.items()
                       if int(bounds[0]) <= int(input_path.stem) <= int(bounds[1])]
            if len(matches) != 1:
                raise RuntimeError(f'Validation scene mapping is not unique: {input_path.name}')
            scene_scores[matches[0]].append(psnr)
        print(f'  val {index}/{len(pairs)} {input_path.name}: '
              f'PSNR={psnr:.4f}, SSIM={ssim:.4f}')
    model.train()
    if scene_ranges and any(not values for values in scene_scores.values()):
        raise RuntimeError('At least one validation scene has no images.')
    macro_psnr = (float(np.mean([np.mean(v) for v in scene_scores.values()]))
                  if scene_ranges else float(np.mean(psnr_values)))
    return float(np.mean(psnr_values)), float(np.mean(ssim_values)), macro_psnr


def append_csv(path, fieldnames, row):
    path = Path(path)
    new_file = not path.exists()
    with path.open('a', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_loss_curve(output_root):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is unavailable; CSV loss logs remain complete.')
        return
    path = Path(output_root) / 'epoch_loss.csv'
    if not path.exists():
        return
    with path.open('r', encoding='utf-8-sig', newline='') as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epochs = [int(row['epoch']) for row in rows]
    figure, axis = plt.subplots(figsize=(8, 5))
    for field, label in [('total_loss', 'total'), ('Z_L1', 'output L1'),
                         ('Z_VGG', 'output VGG'), ('Dis', 'discriminator')]:
        axis.plot(epochs, [float(row[field]) for row in rows], label=label)
    axis.set_xlabel('Epoch')
    axis.set_ylabel('Mean loss')
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(Path(output_root) / 'loss_curve.png', dpi=180)
    plt.close(figure)


def save_checkpoint(path, model, schedulers, epoch, iteration, best_psnr):
    state = {
        'epoch': epoch,
        'iteration': iteration,
        'best_psnr': best_psnr,
        'model': model.state_dict(),
        'optimizer_G': model.optimizer_G.state_dict(),
        'scheduler_G': schedulers[0].state_dict(),
    }
    if hasattr(model, 'optimizer_D'):
        state['optimizer_D'] = model.optimizer_D.state_dict()
        state['scheduler_D'] = schedulers[1].state_dict()
    torch.save(state, path)


def load_pretrained(model, path, strict):
    try:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location='cpu')
    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        checkpoint = checkpoint['model']
    normalized_checkpoint = {}
    for key, value in checkpoint.items():
        key = key.removeprefix('module.')
        # The official checkpoint was saved with a torchvision VGG wrapper
        # named ``features``; this repository exposes the same Sequential
        # layers as ``model``. The layer indices and tensors are identical.
        if key.startswith('vgg.features.'):
            key = 'vgg.model.' + key[len('vgg.features.'):]
        normalized_checkpoint[key] = value
    checkpoint = normalized_checkpoint
    result = model.load_state_dict(checkpoint, strict=strict)
    print(f'Loaded official pretrained weights: {path}')
    if not strict:
        print(f'  missing keys: {len(result.missing_keys)}, '
              f'unexpected keys: {len(result.unexpected_keys)}')
        critical = [key for key in result.missing_keys
                    if key.startswith(('warp_net.', 'color_net.', 'vgg.',
                                       'discriminator.'))]
        if critical:
            raise RuntimeError(
                'Official generator weights are missing from the checkpoint: '
                f'{critical[:10]}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', required=True, help='YAML configuration file')
    args = parser.parse_args()
    with open(args.opt, 'r', encoding='utf-8') as file:
        opt = yaml.safe_load(file)

    if int(opt.get('num_gpu', 1)) != 1:
        raise ValueError('This controlled comparison is configured for one GPU.')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU is required.')
    seed = int(opt.get('seed', 42))
    seed_everything(seed)
    device = torch.device('cuda:0')
    torch.backends.cudnn.benchmark = True

    train_opt = opt['datasets']['train']
    train_set = UnderwaterPairedDataset(
        train_opt['input_dir'], train_opt['target_dir'],
        patch_size=train_opt['patch_size'],
        horizontal_flip=train_opt.get('horizontal_flip', True))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_set, batch_size=int(train_opt['batch_size']), shuffle=True,
        num_workers=int(train_opt.get('num_workers', 4)), pin_memory=True,
        drop_last=bool(train_opt.get('drop_last', False)),
        worker_init_fn=seed_worker, generator=generator,
        persistent_workers=int(train_opt.get('num_workers', 4)) > 0)
    val_opt = opt['datasets']['val']
    val_pairs = collect_pairs(val_opt['input_dir'], val_opt['target_dir'])

    train_cfg = opt['train']
    expected_batches = int(train_cfg['expected_batches_per_epoch'])
    if len(train_loader) != expected_batches:
        raise RuntimeError(
            f'Expected {expected_batches} batches/epoch but got '
            f'{len(train_loader)}. Check training image count and batch size.')
    epochs = int(train_cfg['epochs'])
    expected_iterations = int(train_cfg['expected_total_iterations'])
    if len(train_loader) * epochs != expected_iterations:
        raise RuntimeError('Configured epoch/iteration totals are inconsistent.')

    model_opt = dict(opt['model'])
    pretrained = model_opt.pop('pretrained')
    strict_load = bool(model_opt.pop('strict_load', False))
    model_args = SimpleNamespace(**model_opt)
    model = networks.Model(model_args).to(device)
    lr = float(train_cfg['learning_rate'])
    betas = tuple(float(x) for x in train_cfg['optimizer_betas'])
    for optimizer in [model.optimizer_G] + (
            [model.optimizer_D] if hasattr(model, 'optimizer_D') else []):
        for group in optimizer.param_groups:
            group['lr'] = lr
            group['betas'] = betas
    load_pretrained(model, pretrained, strict_load)

    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
        model.optimizer_G, T_max=expected_iterations,
        eta_min=float(train_cfg['min_learning_rate']))]
    if hasattr(model, 'optimizer_D'):
        schedulers.append(torch.optim.lr_scheduler.CosineAnnealingLR(
            model.optimizer_D, T_max=expected_iterations,
            eta_min=float(train_cfg['min_learning_rate'])))

    output_root = Path(opt['save']['root'])
    models_dir = output_root / 'models'
    states_dir = output_root / 'training_states'
    output_root.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(exist_ok=True)
    states_dir.mkdir(exist_ok=True)
    loss_fields = ['epoch', 'iteration', 'lr', 'total_loss', 'X_L1',
                   'Y_L1', 'Y_VGG', 'Z_L1', 'Z_VGG', 'Z_Adv', 'Dis']
    start_epoch, iteration, best_psnr = 1, 0, float('-inf')
    resume_path = opt['save'].get('resume_state')
    if resume_path:
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state['model'], strict=True)
        model.optimizer_G.load_state_dict(state['optimizer_G'])
        schedulers[0].load_state_dict(state['scheduler_G'])
        if hasattr(model, 'optimizer_D'):
            model.optimizer_D.load_state_dict(state['optimizer_D'])
            schedulers[1].load_state_dict(state['scheduler_D'])
        start_epoch = int(state['epoch']) + 1
        iteration = int(state['iteration'])
        best_psnr = float(state.get('best_psnr', best_psnr))
        if iteration != (start_epoch - 1) * len(train_loader):
            raise RuntimeError('Resume checkpoint must be at an epoch boundary.')
        for name in ('loss_history.csv', 'validation_metrics.csv'):
            truncate_csv_after(output_root / name, iteration)
        epoch_csv = output_root / 'epoch_loss.csv'
        if epoch_csv.exists():
            with epoch_csv.open('r', newline='', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                fields = reader.fieldnames
                rows = [row for row in reader if int(row['epoch']) < start_epoch]
            with epoch_csv.open('w', newline='', encoding='utf-8') as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        print(f'Resumed training from epoch {start_epoch}.')

    print(f'Training pairs: {len(train_set)}; validation pairs: {len(val_pairs)}')
    print(f'Batch size: {train_opt["batch_size"]}; '
          f'batches/epoch: {len(train_loader)}; epochs: {epochs}')
    model.train()
    for epoch in range(start_epoch, epochs + 1):
        epoch_sums = {name: 0.0 for name in loss_fields[3:]}
        for batch_index, (input_tensor, target_tensor, _) in enumerate(
                train_loader, 1):
            iteration += 1
            input_tensor = input_tensor.to(device, non_blocking=True)
            target_tensor = target_tensor.to(device, non_blocking=True)
            losses = model.optimize_parameters(input_tensor, target_tensor)
            values = {name: float(value.detach().item())
                      for name, value in losses.items()}
            total_loss = sum(values.get(name, 0.0) * model.weights[name]
                             for name in model.weights)
            values['total_loss'] = total_loss
            for scheduler in schedulers:
                scheduler.step()
            row = {'epoch': epoch, 'iteration': iteration,
                   'lr': model.optimizer_G.param_groups[0]['lr']}
            row.update({name: values.get(name, '') for name in loss_fields[3:]})
            append_csv(output_root / 'loss_history.csv', loss_fields, row)
            for name in epoch_sums:
                epoch_sums[name] += float(values.get(name, 0.0))
            if batch_index == 1 or batch_index % int(
                    train_cfg.get('print_every', 10)) == 0:
                print(f'Epoch {epoch:03d}/{epochs}, '
                      f'batch {batch_index:03d}/{len(train_loader)}, '
                      f'iter {iteration:06d}, loss={total_loss:.6f}, '
                      f'lr={row["lr"]:.8f}')

        epoch_row = {'epoch': epoch}
        epoch_row.update({name: value / len(train_loader)
                          for name, value in epoch_sums.items()})
        append_csv(output_root / 'epoch_loss.csv',
                   ['epoch'] + list(epoch_sums), epoch_row)

        validate_every = int(opt['validation']['every_epochs'])
        if epoch % validate_every == 0:
            val_psnr, val_ssim, macro_psnr = validate(
                model, val_pairs, device, opt['validation'])
            append_csv(output_root / 'validation_metrics.csv',
                       ['epoch', 'iteration', 'psnr', 'ssim', 'scene_macro_psnr'],
                       {'epoch': epoch, 'iteration': iteration,
                        'psnr': val_psnr, 'ssim': val_ssim,
                        'scene_macro_psnr': macro_psnr})
            print(f'Validation epoch {epoch}: PSNR={val_psnr:.4f}, '
                  f'SSIM={val_ssim:.4f}, macro PSNR={macro_psnr:.4f}')
            if macro_psnr > best_psnr:
                best_psnr = macro_psnr
                save_checkpoint(models_dir / 'best_psnr.pth', model,
                                schedulers, epoch, iteration, best_psnr)
                print('Saved new best-PSNR checkpoint.')

        if epoch % int(opt['save']['every_epochs']) == 0:
            save_checkpoint(models_dir / f'epoch_{epoch:04d}.pth', model,
                            schedulers, epoch, iteration, best_psnr)
            save_checkpoint(states_dir / 'training_state_latest.pth', model,
                            schedulers, epoch, iteration, best_psnr)
            save_loss_curve(output_root)

        save_checkpoint(models_dir / 'latest.pth', model, schedulers,
                        epoch, iteration, best_psnr)

    if iteration != expected_iterations:
        raise RuntimeError(
            f'Training ended at {iteration}, expected {expected_iterations}.')
    save_loss_curve(output_root)
    print('Training completed without early stopping.')


if __name__ == '__main__':
    main()
