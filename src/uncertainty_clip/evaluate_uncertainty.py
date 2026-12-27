"""Matched ordinary/deterministic-dropout/MC ImageNet classification evaluation."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

import numpy as np
import open_clip
from open_clip import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES, build_zero_shot_classifier
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from uncertainty_clip.dropout import configure_feature_dropout, configure_visual_dropout, mc_dropout
from uncertainty_clip.uncertainty import entropy, summarize, paired_differences


@torch.inference_mode()
def collect(model, loader, classifier, device, passes=1, stochastic=False, scale=None):
    """Keep only batch probabilities and per-image summaries, never T×N×C logits."""
    if passes < 1:
        raise ValueError('passes must be positive')
    model.eval()
    buffers = {name: value.clone() for name, value in model.named_buffers()}
    scale = float(model.logit_scale.exp().item()) if scale is None else scale
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Logit scale must be finite and positive')
    batches = []
    for batch_number, (images, targets) in enumerate(loader):
        images = images.to(device)
        n, classes = len(images), classifier.shape[1]
        mean = torch.zeros(n, classes, device=device)
        log_target_mass = torch.full((n,), -torch.inf, device=device)
        target_device = targets.to(device)
        expected_entropy = torch.zeros(n, device=device)
        cosine = torch.zeros(n, device=device)
        votes = torch.zeros(n, classes, device=device)
        with mc_dropout(model) if stochastic else nullcontext():
            for _ in range(passes):
                features = model.encode_image(images, normalize=True)
                similarities = features.float() @ classifier.float()
                log_probabilities = (scale * similarities).log_softmax(dim=-1)
                probabilities = log_probabilities.exp()
                log_target_mass = torch.logaddexp(log_target_mass, log_probabilities[torch.arange(n, device=device), target_device])
                if not torch.isfinite(probabilities).all():
                    raise FloatingPointError('Nonfinite predictive probabilities')
                mean += probabilities / passes
                expected_entropy += -(probabilities * probabilities.clamp_min(1e-30).log()).sum(-1) / passes
                cosine += similarities.max(-1).values / passes
                votes.scatter_add_(1, probabilities.argmax(-1)[:, None], torch.ones(n, 1, device=device))
        probabilities = mean.cpu().numpy()
        labels = targets.numpy()
        prediction = probabilities.argmax(-1)
        total_entropy = entropy(probabilities)
        rows = {'target': labels, 'prediction': prediction, 'correct': prediction == labels,
                'top5': (np.argsort(probabilities, axis=-1)[:, -min(5, classes):] == labels[:, None]).any(-1),
                'confidence': probabilities.max(-1), 'entropy': total_entropy,
                'mutual_information': np.maximum(0, total_entropy-expected_entropy.cpu().numpy()),
                'consistency': (votes.max(-1).values / passes).cpu().numpy(), 'cosine': cosine.cpu().numpy(),
                'nll': (-log_target_mass + math.log(passes)).cpu().numpy(),
                'brier': (probabilities**2).sum(-1)-2*probabilities[np.arange(n), labels]+1}
        batches.append(rows)
        if batch_number % 25 == 0:
            print(f'Evaluated {(batch_number+1)*loader.batch_size} / {len(loader.dataset)} images', flush=True)
    if not batches:
        raise ValueError('Evaluation dataset is empty')
    if any(not torch.equal(value, buffers[name]) for name, value in model.named_buffers()):
        raise RuntimeError('Model buffers changed during MC evaluation')
    return {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}, scale


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--dropout', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='Optional original epoch-32 checkpoint')
    parser.add_argument('--imagenet-val', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', default='RN50-quickgelu')
    parser.add_argument('--passes', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--logit-scale', type=float, help='Optional fixed common scale; never fitted on evaluation labels')
    args = parser.parse_args()
    if args.passes < 2 or args.batch_size < 1 or args.workers < 0 or args.bootstrap < 1:
        parser.error('Use >=2 passes, positive batch/bootstrap and nonnegative workers')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'report.json').exists():
        parser.error('Output already contains a report; choose a fresh directory')
    recipe_path = args.dropout.parent.parent / 'dropout.json'
    recipe = json.loads(recipe_path.read_text())
    if recipe['model'] != args.model or not 0 < recipe['probability'] < 1:
        raise ValueError('Checkpoint dropout recipe/model mismatch')
    conditions = ([('reference', args.reference, False, False)] if args.reference else []) + [
        ('control', args.control, False, False), ('dropout_off', args.dropout, True, False),
        ('mc', args.dropout, True, True)]
    report = {'precision': 'fp32', 'protocol': 'ImageNet-1K zero-shot, fixed 80 prompts; probabilities conditional on these 1000 classes',
              'settings': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              'dropout_recipe': recipe, 'conditions': {}}
    saved = {}
    for name, checkpoint_path, has_dropout, stochastic in conditions:
        torch.manual_seed(args.seed)
        model, _, transform = open_clip.create_model_and_transforms(args.model, pretrained=None, device=args.device)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['state_dict'], strict=True)
        if has_dropout:
            configure = configure_feature_dropout if recipe.get('placement', 'spatial') == 'feature' else configure_visual_dropout
            sites = configure(model, recipe['probability'])
            if sites != recipe['sites']:
                raise ValueError('Dropout site layout differs from training recipe')
        model.eval()
        dataset = ImageFolder(args.imagenet_val, transform=transform)
        if len(dataset) != 50000 or len(dataset.classes) != 1000:
            raise ValueError('Expected complete ImageNet validation, 50K images / 1K classes')
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        classifier = build_zero_shot_classifier(model, open_clip.get_tokenizer(args.model),
            IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES, device=args.device, num_classes_per_batch=10)
        started = time.monotonic()
        rows, scale = collect(model, loader, classifier, args.device,
                              args.passes if stochastic else 1, stochastic, args.logit_scale)
        steps = [int(state['step']) for state in checkpoint.get('optimizer', {}).get('state', {}).values() if 'step' in state]
        report['conditions'][name] = {'native_optimizer_steps_minmax': [min(steps), max(steps)] if steps else None, 'checkpoint': str(checkpoint_path), 'epoch': checkpoint['epoch'],
            'seconds_image_evaluation': time.monotonic()-started, 'logit_scale': scale,
            'passes': args.passes if stochastic else 1, **summarize(rows)}
        with (args.output_dir / f'{name}.npz').open('wb') as stream:
            np.savez_compressed(stream, **rows)
        saved[name] = rows
        del model, classifier, checkpoint, loader
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()
    report['paired_comparisons'] = {}
    for first, second in [('control', 'dropout_off'), ('dropout_off', 'mc'), ('control', 'mc')]:
        report['paired_comparisons'][f'{second}_minus_{first}'] = paired_differences(
            saved[first], saved[second], args.bootstrap, args.seed)
    (args.output_dir / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
