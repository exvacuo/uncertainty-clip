"""Known uncertainty orderings, tie behaviour, and real CLIP MC inference."""

import copy
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import open_clip
import torch
from torch.utils.data import DataLoader, TensorDataset

from uncertainty_clip.dropout import configure_feature_dropout, mc_dropout
from uncertainty_clip.evaluate_uncertainty import collect
from uncertainty_clip.uncertainty import detection, risk_curve, summarize, paired_differences
from uncertainty_clip import train


class UncertaintyTests(unittest.TestCase):
    def test_error_detection_and_ties_have_known_answers(self):
        errors = np.array([0, 0, 1, 1])
        self.assertEqual(detection(errors, errors), {'auroc': 1., 'auprc': 1.})
        self.assertEqual(detection(errors, np.ones(4)), {'auroc': .5, 'auprc': .5})
        self.assertEqual(detection(errors, -errors)['auroc'], 0.)
        np.testing.assert_allclose(risk_curve(errors, np.ones(4)), .5)
        np.testing.assert_allclose(risk_curve(errors, errors), [0, 0, 1/3, .5])
        self.assertIsNone(detection(np.zeros(4), np.ones(4))['auroc'])
        with self.assertRaises(ValueError):
            risk_curve(errors, [0, 1, np.nan, 2])

    def test_feature_placement_preserves_state_and_freezes_bn(self):
        from open_clip.model import CLIP
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = CLIP(embed_dim=16, vision_cfg=dict(image_size=32, layers=[1, 1, 1, 1], width=2),
                     text_cfg=dict(context_length=8, vocab_size=128, width=32, heads=4, layers=1)).eval()
        original = copy.deepcopy(model)
        state_keys = list(model.state_dict())
        self.assertEqual(configure_feature_dropout(model, .1), ['visual.mc_feature_dropout'])
        self.assertEqual(state_keys, list(model.state_dict()))
        images = torch.randn(4, 3, 32, 32)
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(original.encode_image(images), model.encode_image(images)))
        classifier = torch.nn.functional.normalize(torch.randn(16, 6), dim=0)
        loader = DataLoader(TensorDataset(images, torch.tensor([0, 1, 2, 3])), batch_size=2)
        deterministic, _ = collect(model, loader, classifier, 'cpu')
        stochastic, _ = collect(model, loader, classifier, 'cpu', passes=10, stochastic=True)
        self.assertTrue(np.all(deterministic['consistency'] == 1))
        self.assertTrue(np.allclose(deterministic['mutual_information'], 0, atol=1e-5))
        self.assertGreater(stochastic['mutual_information'].max(), 0)
        self.assertTrue(np.isfinite(stochastic['nll']).all())
        report = summarize(stochastic)
        self.assertEqual(report['samples'], 4)
        json.dumps(report, allow_nan=False)
        identical = paired_differences(stochastic, stochastic, samples=10)
        self.assertEqual(identical['accuracy_difference_ci95'], [0, 0])
        self.assertEqual(identical['confidence_aurc_difference_ci95'], [0, 0])
        with self.assertRaises(ValueError):
            configure_feature_dropout(model, .1)

    def test_real_native_continuation_has_matched_initial_weights_and_fresh_optimizers(self):
        import csv
        import logging
        from PIL import Image
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'feature-pilot-tiny.json'
            config.write_text(json.dumps({'embed_dim': 16,
                'vision_cfg': {'image_size': 32, 'layers': [1, 1, 1, 1], 'width': 2},
                'text_cfg': {'context_length': 77, 'vocab_size': 49408, 'width': 32, 'heads': 4, 'layers': 1}}))
            open_clip.add_model_config(config)
            initial = open_clip.create_model('feature-pilot-tiny').state_dict()
            checkpoint = root / 'epoch_32.pt'
            torch.save({'epoch': 32, 'state_dict': initial}, checkpoint)
            csv_path = root / 'train.csv'
            with csv_path.open('w') as stream:
                writer = csv.writer(stream)
                writer.writerow(['filepath', 'title'])
                for index in range(4):
                    image = root / f'{index}.jpg'
                    Image.new('RGB', (32, 32), (index*45, 50, 180)).save(image)
                    writer.writerow([image, f'scene {index}'])
            original = train.native.train_one_epoch
            calls = []
            def check_initial(model, data, loss, epoch, optimizer, *args, **kwargs):
                self.assertEqual(epoch, 0)
                self.assertFalse(optimizer.state)
                self.assertTrue(all(torch.equal(value, initial[key]) for key, value in model.state_dict().items()))
                calls.append(True)
                return original(model, data, loss, epoch, optimizer, *args, **kwargs)
            handlers = set(logging.root.handlers)
            try:
                for name, extra in [('control', []), ('feature', ['--mc-dropout', '.1', '--mc-dropout-placement', 'feature'])]:
                    args = ['--model', 'feature-pilot-tiny', '--pretrained', str(checkpoint),
                            '--train-data', str(csv_path), '--logs', str(root), '--name', name,
                            '--batch-size', '2', '--workers', '0', '--epochs', '1', '--warmup', '0',
                            '--device', 'cpu', '--precision', 'fp32', '--seed', '42', '--lr', '.00001']
                    with patch.object(train.native, 'train_one_epoch', check_initial):
                        train.main(args + extra)
                    trained = torch.load(root / name / 'checkpoints/epoch_1.pt', weights_only=True)
                    for key in ('visual.conv1.weight', 'token_embedding.weight'):
                        self.assertFalse(torch.equal(trained['state_dict'][key], initial[key]))
            finally:
                for handler in set(logging.root.handlers)-handlers:
                    logging.root.removeHandler(handler)
                    handler.close()
            self.assertEqual(len(calls), 2)

    def test_pilot_dry_run_excludes_holdout_and_matches_training_settings(self):
        from uncertainty_clip.splits import prepare_split
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data'
            (data / 'manifests').mkdir(parents=True)
            rows = []
            for i in range(112):
                name = f'cc12m-train-{i:04d}.tar'
                (data / name).touch()
                rows.append({'name': name, 'samples': 2, 'sha256': '0'*64})
            (data / 'source.json').write_text(json.dumps({'repo':'fixture', 'revision':'pinned', 'shards':rows}))
            (data / 'manifests/dataset.json').write_text(json.dumps({'repo':'fixture', 'revision':'pinned',
                'shards':[row['name'] for row in rows], 'samples':224}))
            split = prepare_split(data)
            script = Path(__file__).resolve().parents[1] / 'scripts/run_mc_pilot.py'
            result = subprocess.run([sys.executable, str(script), '--data-dir', str(data),
                '--initial-checkpoint', str(root/'epoch_32.pt'), '--imagenet-val', str(root/'val'),
                '--logs', str(root/'runs'), '--dry-run'], check=True, capture_output=True, text=True)
            plan = json.loads(result.stdout)
            self.assertEqual(len(plan['selection']['shards']), 100)
            self.assertFalse(set(plan['selection']['shards']) & set(split['validation']['shards']))
            control, dropout, evaluation = plan['commands']
            for flag in ('--pretrained', '--train-data', '--epochs', '--batch-size', '--lr', '--warmup', '--seed'):
                self.assertEqual(control[control.index(flag)+1], dropout[dropout.index(flag)+1])
            self.assertNotIn('--mc-dropout', control)
            self.assertEqual(dropout[dropout.index('--mc-dropout-placement')+1], 'feature')
            self.assertIn('uncertainty_clip.evaluate_uncertainty', evaluation)
            self.assertFalse((root/'runs').exists())

    def test_native_feature_factory_accepts_local_initialization_only_and_saves_layout(self):
        from open_clip.model import CLIP
        model = CLIP(embed_dim=16, vision_cfg=dict(image_size=32, layers=[1, 1, 1, 1], width=2),
                     text_cfg=dict(context_length=8, vocab_size=128, width=32, heads=4, layers=1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'epoch_32.pt'
            checkpoint.touch()
            args = ['--model', 'test-feature', '--logs', directory, '--name', 'pilot',
                    '--mc-dropout', '.1', '--mc-dropout-placement', 'feature', '--pretrained', str(checkpoint)]
            def native(arguments):
                built, _, _ = train.native.create_model_and_transforms()
                return built
            with patch.object(train.native, 'create_model_and_transforms', return_value=(model, None, None)), \
                    patch.object(train.native, 'main', side_effect=native):
                self.assertIs(train.main(args), model)
            recipe = json.loads((root / 'pilot/dropout.json').read_text())
            self.assertEqual(recipe['placement'], 'feature')
            self.assertEqual(recipe['sites'], ['visual.mc_feature_dropout'])
            with self.assertRaisesRegex(ValueError, 'recipe changed'):
                train.main(args + ['--mc-dropout-placement', 'spatial'])
            with self.assertRaises(ValueError):
                train.main(args + ['--name', 'different', '--pretrained', 'openai'])
