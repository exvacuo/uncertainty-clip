"""Bounded-memory COCO multi-caption retrieval for ordinary CLIP checkpoints."""

import argparse
from contextlib import contextmanager
import copy
import logging
from unittest.mock import patch
import json
from pathlib import Path

import open_clip
from open_clip_train.data import get_wds_dataset
from open_clip_train.precision import get_autocast
from open_clip import get_input_dtype
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


class CocoImages(Dataset):
    def __init__(self, path, transform, split='val'):
        self.path = Path(path).resolve()
        self.manifest = json.loads(self.path.read_text())
        if self.manifest.get('protocol') != 'coco-karpathy-all-captions' or self.manifest.get('split') != split:
            raise ValueError(f'Expected a Karpathy {split} manifest')
        self.rows = self.manifest['images']
        ids = [row['image_id'] for row in self.rows]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('COCO manifest needs unique image IDs')
        if any(not row['captions'] or any(not isinstance(c, str) or not c.strip() for c in row['captions']) for row in self.rows):
            raise ValueError('Every COCO image needs nonempty captions')
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(self.path.parent / self.rows[index]['filepath']) as image:
            return self.transform(image.convert('RGB'))


def retrieval_metrics(images, texts, owners, chunk_size=128):
    """Top-k both ways; owners maps each caption to its one correct image."""
    owners = torch.as_tensor(owners, dtype=torch.long)
    if chunk_size < 1 or len(owners) != len(texts) or not len(images) or not len(texts):
        raise ValueError('Nonempty aligned features and a positive chunk size are required')
    if owners.min() < 0 or owners.max() >= len(images) or len(owners.unique()) != len(images):
        raise ValueError('Each image must own at least one caption')
    images, texts = images.float().cpu(), texts.float().cpu()
    if not torch.isfinite(images).all() or not torch.isfinite(texts).all():
        raise FloatingPointError('Nonfinite retrieval features')
    results = {}
    for direction, queries, candidates in [('image_to_text', images, texts), ('text_to_image', texts, images)]:
        hits = {k: 0 for k in (1, 5, 10)}
        for start in range(0, len(queries), chunk_size):
            scores = queries[start:start + chunk_size] @ candidates.T
            top = scores.topk(min(10, len(candidates)), dim=1).indices
            if direction == 'image_to_text':
                correct = owners[top] == torch.arange(start, start + len(scores))[:, None]
            else:
                correct = top == owners[start:start + len(scores), None]
            for k in hits:
                hits[k] += correct[:, :min(k, len(candidates))].any(dim=1).sum().item()
        results.update({f'{direction}_R@{k}': count / len(queries) for k, count in hits.items()})
    return {**results, 'images': len(images), 'captions': len(texts)}


@torch.inference_mode()
def evaluate_coco(model, manifest, transform, tokenizer, device='cpu', precision='fp32',
                  batch_size=128, workers=4, split='val'):
    dataset = CocoImages(manifest, transform, split)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    device = torch.device(device)
    autocast = get_autocast(precision, device_type=device.type)
    dtype = get_input_dtype(precision)
    model.eval()
    images, texts, captions, owners = [], [], [], []
    for index, row in enumerate(dataset.rows):
        captions.extend(row['captions'])
        owners.extend([index] * len(row['captions']))
    for batch in loader:
        with autocast():
            features = model.encode_image(batch.to(device=device, dtype=dtype), normalize=True)
        images.append(features.float().cpu())
    for start in range(0, len(captions), batch_size):
        tokens = tokenizer(captions[start:start + batch_size]).to(device)
        with autocast():
            features = model.encode_text(tokens, normalize=True)
        texts.append(features.float().cpu())
    return retrieval_metrics(torch.cat(images), torch.cat(texts), owners)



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
        loss = (torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels)) / 2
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


@contextmanager
def training_evaluation(native, coco_path):
    """Adapt validation only; leave native training, backward and optimizer untouched."""
    original_get_data = native.get_data
    transform = None

    def get_data(args, preprocess_fns, epoch=0, tokenizer=None):
        nonlocal transform
        transform = preprocess_fns[1]
        data = original_get_data(args, preprocess_fns, epoch=epoch, tokenizer=tokenizer)
        val_args = copy.copy(args)
        val_args.workers = 0  # fixed stream, fixed negatives, one final partial batch
        data['val'] = get_wds_dataset(val_args, transform, False, tokenizer=tokenizer)
        return data

    def save(args, stage, epoch, metrics, writer):
        row = {'stage': stage, 'epoch': epoch, **metrics}
        logging.info('Validation %s', json.dumps(row, allow_nan=False))
        if args.save_logs:
            with (Path(args.checkpoint_path) / 'validation.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            if writer:
                for name, value in metrics.items():
                    writer.add_scalar(f'{stage}/{name}', value, epoch)

    def evaluate(model, data, epoch, args, tb_writer=None, tokenizer=None):
        if not args.val_frequency or not (epoch % args.val_frequency == 0 or epoch == args.epochs):
            return {}
        metrics = holdout_loss(model, data['val'].dataloader, args.device, args.precision, args.val_num_samples)
        save(args, 'cc12m_validation', epoch, metrics, tb_writer)
        metrics = evaluate_coco(model, coco_path, transform, tokenizer, args.device, args.precision,
                                batch_size=128, workers=0, split='val')
        save(args, 'coco_validation', epoch, metrics, tb_writer)
        return metrics

    dataset = CocoImages(coco_path, None, 'val')
    for row in dataset.rows:
        if not (dataset.path.parent / row['filepath']).is_file():
            raise FileNotFoundError(dataset.path.parent / row['filepath'])
    with patch.object(native, 'get_data', get_data), patch.object(native, 'evaluate', evaluate):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--coco-data', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--model', default='RN50-quickgelu')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--precision', default='amp')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('Use positive batch size and nonnegative workers')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model, _, transform = open_clip.create_model_and_transforms(args.model, pretrained=None,
                                                               device=args.device, output_dict=True)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    metrics = evaluate_coco(model, args.coco_data, transform, open_clip.get_tokenizer(args.model),
                            args.device, args.precision, args.batch_size, args.workers, args.split)
    metrics.update(epoch=checkpoint['epoch'], protocol='coco-karpathy-all-captions', split=args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
