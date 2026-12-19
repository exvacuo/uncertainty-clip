"""Holdout integrity, bounded retrieval and native training/resume integration."""

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import open_clip
from PIL import Image
import torch

from uncertainty_clip import train, evaluate
from uncertainty_clip.evaluate import holdout_loss
from uncertainty_clip.splits import validate_split
from uncertainty_clip.evaluate import retrieval_metrics
from uncertainty_clip.splits import make_split, prepare_split


class EvaluationTests(unittest.TestCase):
    def test_multi_caption_retrieval_uses_any_positive_and_both_directions(self):
        images = torch.eye(2)
        texts = torch.tensor([[1., 0.], [.9, .1], [0., 1.], [.1, .9]])
        for chunk in (1, 128):
            result = retrieval_metrics(images, texts, [0, 0, 1, 1], chunk)
            self.assertEqual(result['image_to_text_R@1'], 1.)
            self.assertEqual(result['text_to_image_R@1'], 1.)
            # Swap caption ownership: top-1 fails but a correct match is in top-5.
            wrong = retrieval_metrics(images, texts, [1, 1, 0, 0], chunk)
            self.assertEqual(wrong['image_to_text_R@1'], 0.)
            self.assertEqual(wrong['text_to_image_R@1'], 0.)
            self.assertEqual(wrong['image_to_text_R@5'], 1.)
            self.assertEqual(wrong['text_to_image_R@5'], 1.)
        with self.assertRaises(ValueError):
            retrieval_metrics(images, texts, [0, 0, 0, 0])

    def test_holdout_counts_partial_batch_and_rejects_missing_or_nonfinite(self):
        class Constant(torch.nn.Module):
            def forward(self, image, text):
                return {'image_features': image, 'text_features': text, 'logit_scale': torch.tensor(1.)}
        model = Constant()
        loader = [(torch.zeros(2, 2), torch.zeros(2, 2)), (torch.zeros(1, 2), torch.zeros(1, 2))]
        result = holdout_loss(model, loader, 'cpu', 'fp32', 3)
        self.assertAlmostEqual(result['full_batch_loss'], torch.log(torch.tensor(2.)).item())
        self.assertAlmostEqual(result['loss'], 2 / 3 * result['full_batch_loss'])
        self.assertEqual(result['partial_batch_samples'], 1)
        with self.assertRaisesRegex(ValueError, 'expected 4'):
            holdout_loss(model, loader, 'cpu', 'fp32', 4)
        with self.assertRaises(FloatingPointError):
            holdout_loss(model, [(torch.full((2, 2), float('nan')), torch.zeros(2, 2))], 'cpu', 'fp32', 2)

    def fixture(self, root):
        data = root / 'cc12m'
        (data / 'manifests').mkdir(parents=True)
        jpeg = io.BytesIO()
        Image.new('RGB', (32, 32), 'orange').save(jpeg, format='JPEG')
        rows = []
        for index in range(6):
            path = data / f'cc12m-train-{index:04d}.tar'
            with tarfile.open(path, 'w') as archive:
                for sample in range(2):
                    for ext, payload in [('jpg', jpeg.getvalue()), ('txt', f'scene {index} item {sample}'.encode())]:
                        entry = tarfile.TarInfo(f'{index:04d}-{sample}.{ext}')
                        entry.size = len(payload)
                        archive.addfile(entry, io.BytesIO(payload))
            rows.append({'name': path.name, 'samples': 2, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        catalog = {'repo': 'fixture', 'revision': 'pinned', 'shards': rows}
        dataset = {'repo': 'fixture', 'revision': 'pinned', 'shards': [r['name'] for r in rows], 'samples': 12}
        (data / 'source.json').write_text(json.dumps(catalog))
        (data / 'manifests/dataset.json').write_text(json.dumps(dataset))
        prepare_split(data, 2, 42)
        coco = root / 'coco.json'
        images = []
        for index in range(2):
            filename = f'{index}.jpg'
            Image.new('RGB', (32, 32), ('red', 'blue')[index]).save(root / filename)
            images.append({'image_id': index, 'filepath': filename,
                           'captions': [f'caption {index} variant {j}' for j in range(5)]})
        coco.write_text(json.dumps({'protocol': 'coco-karpathy-all-captions', 'split': 'val', 'images': images}))
        return data, coco, catalog, dataset

    def test_split_is_deterministic_disjoint_relocatable_and_refuses_redefinition(self):
        with tempfile.TemporaryDirectory() as directory:
            data, _, catalog, dataset = self.fixture(Path(directory))
            first = (data / 'manifests/split.json').read_bytes()
            split = prepare_split(data, 2, 42)
            self.assertEqual(first, (data / 'manifests/split.json').read_bytes())
            self.assertEqual(split, make_split(catalog, list(reversed(dataset['shards'])), 2, 42))
            self.assertFalse(set(split['train']['shards']) & set(split['validation']['shards']))
            self.assertEqual(split['train']['samples'] + split['validation']['samples'], 12)
            self.assertEqual(split, validate_split(data))
            with self.assertRaisesRegex(ValueError, 'Existing split differs'):
                prepare_split(data, 1, 43)
            changed = json.loads(first)
            changed['validation']['shards'] = changed['train']['shards'][:2]
            (data / 'manifests/split.json').write_text(json.dumps(changed))
            with self.assertRaises(ValueError):
                validate_split(data)

    def test_real_native_shard_training_evaluation_and_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, coco, _, _ = self.fixture(root)
            config = root / 'evaluation-tiny.json'
            config.write_text(json.dumps({'embed_dim': 16,
                'vision_cfg': {'image_size': 32, 'layers': [1, 1, 1, 1], 'width': 2},
                'text_cfg': {'context_length': 77, 'vocab_size': 49408, 'width': 32, 'heads': 4, 'layers': 1}}))
            open_clip.add_model_config(config)
            device = os.environ.get('CLIP_TEST_DEVICE', 'cpu')
            precision = 'amp' if device.startswith('cuda') else 'fp32'
            arguments = ['--data-dir', str(data), '--coco-val', str(coco),
                         '--model', 'evaluation-tiny', '--device', device, '--precision', precision,
                         '--batch-size', '2', '--workers', '0', '--epochs', '2', '--warmup', '0',
                         '--logs', str(root), '--name', 'run', '--seed', '42', '--save-most-recent']
            original = train.native.train_one_epoch

            def interrupted(*args, **kwargs):
                if args[3] == 1:
                    raise InterruptedError('Simulated wall limit after saved epoch 1')
                return original(*args, **kwargs)

            import logging
            handlers = set(logging.root.handlers)
            try:
                with patch.object(train.native, 'train_one_epoch', interrupted):
                    with self.assertRaises(InterruptedError):
                        train.main(arguments)
                self.assertTrue((root / 'run/checkpoints/epoch_latest.pt').exists())
                train.main(arguments + ['--resume', 'latest'])
            finally:
                for handler in set(logging.root.handlers) - handlers:
                    logging.root.removeHandler(handler)
                    handler.close()
            records = [json.loads(row) for row in (root / 'run/checkpoints/validation.jsonl').read_text().splitlines()]
            self.assertEqual([(r['stage'], r['epoch']) for r in records],
                [(stage, epoch) for epoch in (1, 2) for stage in ('cc12m_validation', 'coco_validation')])
            for row in records:
                if row['stage'] == 'cc12m_validation':
                    self.assertEqual(row['samples'], 4)
                else:
                    self.assertEqual(row['captions'], 10)
                    self.assertEqual(row['images'], 2)
            checkpoint = torch.load(root / 'run/checkpoints/epoch_latest.pt', weights_only=True)
            self.assertEqual(checkpoint['epoch'], 2)
            self.assertIn('optimizer', checkpoint)
            self.assertTrue(all(state['step'].item() == 8 for state in checkpoint['optimizer']['state'].values()))
            output = root / 'retrieval.json'
            command = ['evaluate', '--checkpoint', str(root / 'run/checkpoints/epoch_latest.pt'),
                       '--coco-data', str(coco), '--model', 'evaluation-tiny', '--device', device,
                       '--precision', precision, '--workers', '0', '--output', str(output)]
            with patch('sys.argv', command):
                evaluate.main()
            standalone = json.loads(output.read_text())
            monitored = records[-1]
            for key in ('image_to_text_R@1', 'text_to_image_R@1', 'images', 'captions'):
                self.assertEqual(standalone[key], monitored[key])

    def test_evaluation_rejects_external_validation_and_test_monitoring(self):
        with tempfile.TemporaryDirectory() as directory:
            data, coco, _, _ = self.fixture(Path(directory))
            args = ['--data-dir', str(data), '--coco-val', str(coco),
                    '--name', 'run', '--logs', directory]
            native_epoch = train.native.train_one_epoch
            native_backward = __import__('open_clip_train.train', fromlist=['backward']).backward
            def verify_native(_):
                self.assertIs(train.native.train_one_epoch, native_epoch)
                self.assertIs(__import__('open_clip_train.train', fromlist=['backward']).backward, native_backward)

            with patch.object(train.native, 'main', side_effect=verify_native) as native:
                train.main(args)
                native.reset_mock()
                for extra in (['--val-data', 'external.csv'], ['--accum-freq', '8'], ['--mc-dropout', '0.1']):
                    with self.assertRaises(ValueError):
                        train.main(args + extra)
                manifest = json.loads(coco.read_text())
                manifest['split'] = 'test'
                coco.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'Karpathy val'):
                    train.main(args)
                native.assert_not_called()

    def test_karpathy_preparation_maps_ids_and_preserves_every_caption(self):
        script = Path(__file__).resolve().parents[1] / 'scripts/data/setup_coco.py'
        spec = importlib.util.spec_from_file_location('karpathy_setup', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = []
            for index in range(4):
                folder = root / 'images' / ('train2017' if index % 2 else 'val2017')
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f'{index:012d}.jpg').touch()
                entries.append({'cocoid': index, 'split': 'val' if index < 2 else 'test',
                                'sentences': [{'raw': f'caption {j}'} for j in range(6)]})
            source = root / 'dataset_coco.json'
            source.write_text(json.dumps({'images': entries}))
            module.prepare_karpathy(root, root / 'manifests', source, expected_size=2)
            val = json.loads((root / 'manifests/karpathy-val.json').read_text())
            test = json.loads((root / 'manifests/karpathy-test.json').read_text())
            self.assertEqual(len(val['images'][0]['captions']), 6)
            self.assertFalse({r['image_id'] for r in val['images']} & {r['image_id'] for r in test['images']})
            self.assertTrue(all((root / 'manifests' / r['filepath']).is_file() for r in val['images']))
            (root / 'images/val2017/000000000000.jpg').unlink()
            before = (root / 'manifests/karpathy-val.json').read_bytes()
            with self.assertRaises(FileNotFoundError):
                module.prepare_karpathy(root, root / 'manifests', source, expected_size=2)
            self.assertEqual(before, (root / 'manifests/karpathy-val.json').read_bytes())
