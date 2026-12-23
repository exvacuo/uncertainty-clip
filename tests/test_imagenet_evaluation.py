"""Keep the native evaluator and its top-k definition, without NumPy conversion."""

import unittest
from unittest.mock import patch

import torch

from uncertainty_clip import imagenet


class ImageNetEvaluationTests(unittest.TestCase):
    def test_counts_top_k_correctly_including_a_short_final_batch(self):
        logits = torch.tensor([[5., 4., 3., 2., 1., 0.], [0., 1., 2., 3., 4., 5.],
                               [5., 4., 3., 2., 1., 0.]])
        target = torch.tensor([0, 0, 2])
        # First target ranks 1st, second ranks 6th, third ranks 3rd.
        self.assertEqual(imagenet.accuracy(logits, target, (1, 5)), [1., 2.])
        self.assertEqual(imagenet.accuracy(logits[-1:], target[-1:], (1, 5)), [0., 1.])

    def test_forwards_native_flags_and_restores_the_original_function(self):
        original = imagenet.zero_shot.accuracy
        arguments = ['--model', 'RN50-quickgelu', '--imagenet-val', '/val', '--resume', '/epoch_24.pt']

        def run(received):
            self.assertEqual(received, arguments)
            self.assertIs(imagenet.zero_shot.accuracy, imagenet.accuracy)
            return 0

        with patch.object(imagenet.native, 'main', side_effect=run):
            self.assertEqual(imagenet.main(arguments), 0)
        self.assertIs(imagenet.zero_shot.accuracy, original)
