"""Check real RN50 dropout, BatchNorm safety, and the native training adapter."""

import copy
import csv
import json
import logging
from pathlib import Path
import tempfile
import unittest

import open_clip
from open_clip.model import CLIP
import torch
from torch import nn
from PIL import Image

from uncertainty_clip.dropout import configure_visual_dropout, mc_dropout
from uncertainty_clip.train import main


def tiny():
    return CLIP(embed_dim=16,
                vision_cfg=dict(image_size=32, layers=[1, 1, 1, 1], width=2),
                text_cfg=dict(context_length=8, vocab_size=128, width=32, heads=4, layers=1))


class DropoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sites_and_atomic_rejection(self):
        with torch.device("meta"):
            model = open_clip.create_model("RN50", pretrained=None, device="meta")
        keys = list(model.state_dict())
        self.assertEqual(len(configure_visual_dropout(model, 0.1)), 51)
        self.assertEqual(keys, list(model.state_dict()))
        with self.assertRaises(ValueError):
            configure_visual_dropout(model, 0.1)
        with torch.device("meta"):
            wrong = open_clip.create_model("ViT-B-32", pretrained=None, device="meta")
        with self.assertRaises(ValueError):
            configure_visual_dropout(wrong, 0.1)
        malformed = tiny()
        malformed.visual.layer4[0].act3 = nn.Identity()
        with self.assertRaises(ValueError):
            configure_visual_dropout(malformed, 0.1)
        self.assertFalse(any(isinstance(m, nn.Dropout2d) for m in malformed.modules()))

    def test_zero_equivalence_stochastic_images_frozen_bn_and_mode_restoration(self):
        torch.manual_seed(42)
        model = tiny().eval()
        modified = copy.deepcopy(model)
        images = torch.randn(4, 3, 32, 32)
        text = torch.randint(0, 128, (4, 8))
        configure_visual_dropout(modified, 0.0)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.encode_image(images), modified.encode_image(images)))
        for module in modified.visual.modules():
            if isinstance(module, nn.Dropout2d):
                module.p = 0.1
        modified.train()
        modes = [module.training for module in modified.modules()]
        buffers = {name: value.clone() for name, value in modified.named_buffers()}
        with torch.no_grad(), mc_dropout(modified):
            self.assertTrue(all(not m.training for m in modified.modules() if isinstance(m, nn.BatchNorm2d)))
            first = modified.encode_image(images)
            self.assertFalse(torch.equal(first, modified.encode_image(images)))
            self.assertTrue(torch.equal(modified.encode_text(text), modified.encode_text(text)))
        self.assertEqual(modes, [module.training for module in modified.modules()])
        self.assertTrue(all(torch.equal(value, buffers[name]) for name, value in modified.named_buffers()))
        with self.assertRaisesRegex(RuntimeError, "test"):
            with mc_dropout(modified):
                raise RuntimeError("test")
        self.assertEqual(modes, [module.training for module in modified.modules()])
        modified.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(modified.encode_image(images), modified.encode_image(images)))

    def test_native_dropout_training_resume_and_recipe_rejection(self):
        import open_clip_train.main as native
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "test-mc-tiny.json"
            config.write_text(json.dumps({"embed_dim":16,
                "vision_cfg":{"image_size":32,"layers":[1,1,1,1],"width":2},
                "text_cfg":{"context_length":77,"vocab_size":49408,"width":32,"heads":4,"layers":1}}))
            open_clip.add_model_config(config)
            manifest = root / "data.csv"
            with manifest.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["filepath", "title"])
                for i in range(4):
                    path = root / f"{i}.jpg"
                    Image.new("RGB", (32, 32), (i*40, 100, 50)).save(path)
                    writer.writerow([path, f"a scene {i}"])
            arguments = ["--model","test-mc-tiny","--train-data",str(manifest),
                         "--val-data",str(manifest),"--logs",str(root),"--name","mc",
                         "--device","cpu","--precision","fp32","--workers","0",
                         "--seed","42","--save-most-recent","--batch-size","2","--epochs","1","--warmup","0","--mc-dropout","0.1"]
            original = native.create_model_and_transforms
            handlers = set(logging.root.handlers)
            try:
                torch.manual_seed(42)
                initial = open_clip.create_model("test-mc-tiny").state_dict()
                main(arguments)
                recipe = json.loads((root / "mc/dropout.json").read_text())
                self.assertEqual(len(recipe["sites"]), 15)
                checkpoint = torch.load(root / "mc/checkpoints/epoch_latest.pt", weights_only=True)
                for key in ("visual.conv1.weight", "token_embedding.weight"):
                    self.assertFalse(torch.equal(initial[key], checkpoint["state_dict"][key]))
                main(arguments + ["--epochs","2","--resume","latest"])
                checkpoint = torch.load(root / "mc/checkpoints/epoch_latest.pt", weights_only=True)
                self.assertEqual(checkpoint["epoch"], 2)
                with self.assertRaisesRegex(ValueError, "recipe changed"):
                    main(arguments + ["--mc-dropout","0.2","--resume","latest"])
                with self.assertRaisesRegex(ValueError, "recipe changed"):
                    main(arguments + ["--mc-dropout","0","--resume","latest"])
                self.assertIs(native.create_model_and_transforms, original)
            finally:
                for handler in set(logging.root.handlers) - handlers:
                    logging.root.removeHandler(handler)
                    handler.close()
