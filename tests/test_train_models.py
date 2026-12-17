"""Check the ordinary RN50 architecture used by the native trainer."""

import unittest

import open_clip
import torch


class EnsembleTrainingTests(unittest.TestCase):
    def test_actual_baseline_architecture_has_no_active_dropout(self):
        # Inspect the full architecture without allocating its parameter storage.
        with torch.device("meta"):
            model = open_clip.create_model("RN50", pretrained=None, device="meta")
        from open_clip.modified_resnet import ModifiedResNet
        self.assertIsInstance(model.visual, ModifiedResNet)
        self.assertEqual([len(getattr(model.visual, f"layer{i}")) for i in range(1, 5)], [3, 4, 6, 3])
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.modules.dropout._DropoutNd):
                self.assertEqual(module.p, 0.0, name)
            if isinstance(module, torch.nn.MultiheadAttention):
                self.assertEqual(module.dropout, 0.0, name)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
