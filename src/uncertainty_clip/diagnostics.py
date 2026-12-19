"""Small diagnostic adapters around the pinned native OpenCLIP training loop."""

from contextlib import contextmanager
import copy
import json
import logging
from pathlib import Path
import time
from unittest.mock import patch

from open_clip import get_input_dtype
from open_clip_train.data import get_wds_dataset
from open_clip_train.precision import get_autocast
import open_clip_train.train as native_train
import torch
import torch.nn.functional as F

from uncertainty_clip.evaluate import CocoImages, evaluate_coco
from uncertainty_clip.splits import digest


def append_metrics(args, stage, epoch, metrics, writer=None):
    row = {'stage': stage, 'epoch': epoch, **metrics}
    logging.info('Diagnostics %s', json.dumps(row, allow_nan=False))
    if args.save_logs:
        path = Path(args.checkpoint_path) / 'diagnostics.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    if writer:
        for name, value in metrics.items():
            if isinstance(value, (float, int)):
                writer.add_scalar(f'{stage}/{name}', value, epoch)
    return row


@torch.inference_mode()
def holdout_loss(model, loader, device, precision, expected_samples):
    """Fixed-order in-batch loss; never allocate a corpus-wide similarity matrix."""
    device = torch.device(device)
    autocast = get_autocast(precision, device_type=device.type)
    dtype = get_input_dtype(precision)
    model.eval()
    count, total, full_count, full_loss, tails, batches = 0, 0., 0, 0., [], 0
    largest = 0
    for images, texts in loader:
        with autocast():
            out = model(images.to(device=device, dtype=dtype), texts.to(device))
        # Compute cross entropy in FP32, even when encoders use AMP.
        logits = out['logit_scale'].float().mean() * out['image_features'].float() @ out['text_features'].float().T
        labels = torch.arange(len(images), device=device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite CC12M held-out loss')
        n = len(images)
        if largest and n > largest:
            raise ValueError('Validation must produce full batches before its final partial batch')
        largest = max(largest, n)
        total += loss.item() * n
        count += n
        batches += 1
        if n == largest:
            full_count += n
            full_loss += loss.item() * n
        else:
            tails.append(n)
    if count != expected_samples or full_count == 0:
        raise ValueError(f'CC12M validation decoded {count} pairs; expected {expected_samples}. Inspect corrupt/missing records.')
    return {'loss': total / count, 'full_batch_loss': full_loss / full_count,
            'samples': count, 'full_batch_samples': full_count, 'batches': batches,
            'batch_size': largest, 'partial_batch_samples': sum(tails)}


def validate_split(root):
    root = Path(root)
    dataset = json.loads((root / 'manifests/dataset.json').read_text())
    split = json.loads((root / 'manifests/split.json').read_text())
    source = json.loads((root / 'source.json').read_text())
    from uncertainty_clip.splits import make_split
    expected = make_split(source, dataset['shards'], len(split['validation']['shards']), split['seed'])
    if split != expected or (split['repo'], split['revision']) != (dataset['repo'], dataset['revision']):
        raise ValueError('CC12M split differs from the deterministic source catalogue selection')
    if sum(split[key]['samples'] for key in ('train', 'validation')) != dataset['samples']:
        raise ValueError('CC12M split counts disagree with dataset manifest')
    return split


@contextmanager
def training_diagnostics(native, root, coco_path, model_factory):
    """Keep optimization native; replace only evaluation and wrap epoch diagnostics."""
    original_epoch = native.train_one_epoch
    transform = None
    validation_loader = None
    actual_tokenizer = None
    original_tokenizer = native.get_tokenizer

    def get_tokenizer(*positional, **kwargs):
        nonlocal actual_tokenizer
        actual_tokenizer = original_tokenizer(*positional, **kwargs)
        return actual_tokenizer

    def create(*positional, **kwargs):
        nonlocal transform
        model, train_transform, transform = model_factory(*positional, **kwargs)
        return model, train_transform, transform

    def train_epoch(model, data, loss, epoch, optimizer, scaler, scheduler, dist_model, args, tb_writer=None):
        if args.accum_freq != 1 or args.world_size != 1:
            raise ValueError('Diagnostics currently require single-process accumulation 1')
        recipe = {'id': 'cc12m-training-diagnostics-v1', 'split_sha256': digest(Path(root) / 'manifests/split.json'),
                  'coco_validation_sha256': digest(coco_path),
                  **{key: getattr(args, key) for key in ('model', 'seed', 'batch_size', 'workers', 'epochs',
                     'opt', 'lr', 'wd', 'beta1', 'beta2', 'eps', 'warmup', 'lr_scheduler', 'precision', 'accum_freq')}}
        recipe_path = Path(args.logs) / args.name / 'training-recipe.json'
        if recipe_path.exists():
            if json.loads(recipe_path.read_text()) != recipe:
                raise ValueError('Training recipe or split changed; use a new named run')
        else:
            if args.resume and list(recipe_path.parent.glob('checkpoints/*.pt')):
                raise ValueError('Cannot resume a checkpoint without the matching v2 recipe')
            recipe_path.write_text(json.dumps(recipe, indent=2) + '\n')
        if validation_loader is None:
            # Decode/validate held-out inputs before spending an epoch on updates.
            evaluate(model, data, epoch, args, tb_writer, actual_tokenizer, initial=True)
        steps, sampled_norms, nonfinite_losses = 0, [], 0
        attempts = data['train'].dataloader.num_batches
        started = time.monotonic()
        if str(args.device).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats(args.device)

        def before_step(opt, positional, keyword):
            nonlocal steps
            if steps % args.log_every_n_steps == 0 or steps + 1 == attempts:
                norms = [torch.linalg.vector_norm(p.grad.detach().float())
                         for group in opt.param_groups for p in group['params'] if p.grad is not None]
                norm = torch.linalg.vector_norm(torch.stack(norms)).item() if norms else 0.
                if not torch.isfinite(torch.tensor(norm)):
                    raise FloatingPointError('Nonfinite unscaled gradient norm')
                sampled_norms.append(norm)
            steps += 1

        backward = native_train.backward

        def checked_backward(total_loss, scaler):
            nonlocal nonfinite_losses
            if not torch.isfinite(total_loss.detach()).all():
                nonfinite_losses += 1
                raise FloatingPointError('Nonfinite training loss; stopping before backward')
            return backward(total_loss, scaler)

        handle = optimizer.register_step_pre_hook(before_step)
        try:
            with patch.object(native_train, 'backward', checked_backward):
                original_epoch(model, data, loss, epoch, optimizer, scaler, scheduler, dist_model, args, tb_writer)
        finally:
            handle.remove()
        if steps == 0:
            raise FloatingPointError('No optimizer updates completed this epoch')
        seconds = time.monotonic() - started
        metrics = {'optimizer_attempts': attempts, 'optimizer_updates': steps,
                   'amp_skipped_updates': attempts - steps, 'nonfinite_losses': nonfinite_losses,
                   'gradient_norm_sampled_mean': sum(sampled_norms) / len(sampled_norms),
                   'gradient_norm_sampled_max': max(sampled_norms),
                   'lr': optimizer.param_groups[0]['lr'], 'logit_scale': model.logit_scale.exp().item(),
                   'seconds': seconds, 'pairs_per_second': data['train'].dataloader.num_samples / seconds}
        if scaler is not None:
            metrics['amp_scale'] = scaler.get_scale()
        if str(args.device).startswith('cuda'):
            metrics['peak_reserved_gib'] = torch.cuda.max_memory_reserved(args.device) / 2**30
            metrics['peak_allocated_gib'] = torch.cuda.max_memory_allocated(args.device) / 2**30
        append_metrics(args, 'train_diagnostics', epoch + 1, metrics, tb_writer)

    def evaluate(model, data, epoch, args, tb_writer=None, tokenizer=None, initial=False):
        nonlocal validation_loader
        if not initial and (not args.val_frequency or not (epoch % args.val_frequency == 0 or epoch == args.epochs)):
            return {}
        if validation_loader is None:
            val_args = copy.copy(args)
            val_args.workers = 0  # one stable stream; fixed negatives and one final partial batch
            validation_loader = get_wds_dataset(val_args, transform, False, tokenizer=tokenizer).dataloader
        metrics = holdout_loss(model, validation_loader, args.device, args.precision, args.val_num_samples)
        append_metrics(args, 'cc12m_preflight' if initial else 'cc12m_validation', epoch, metrics, tb_writer)
        metrics = evaluate_coco(model, coco_path, transform, tokenizer, args.device, args.precision,
                                batch_size=128, workers=0, split='val')
        append_metrics(args, 'coco_preflight' if initial else 'coco_validation', epoch, metrics, tb_writer)
        return metrics

    # Validate images/metadata before allocating the model or starting an epoch.
    dataset = CocoImages(coco_path, None, 'val')
    for row in dataset.rows:
        if not (dataset.path.parent / row['filepath']).is_file():
            raise FileNotFoundError(dataset.path.parent / row['filepath'])
    with patch.object(native, 'create_model_and_transforms', create), \
            patch.object(native, 'get_tokenizer', get_tokenizer), \
            patch.object(native, 'train_one_epoch', train_epoch), patch.object(native, 'evaluate', evaluate):
        yield
