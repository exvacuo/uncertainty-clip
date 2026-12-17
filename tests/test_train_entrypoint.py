"""The project entrypoint preserves native recipe choices and explicit resume."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from open_clip_train.params import parse_args
from uncertainty_clip import train


class TrainingEntrypointTests(unittest.TestCase):
    def test_ordinary_delegates_with_only_project_conventions(self):
        supplied = ["--train-data", "/data/shard-{0000..0001}.tar", "--dataset-type", "webdataset",
                    "--train-num-samples", "1024", "--batch-size", "64", "--accum-freq", "8",
                    "--epochs", "32", "--lr", "0.0003", "--wd", "0.1", "--warmup", "2000",
                    "--device", "cpu", "--precision", "fp32", "--seed", "7"]
        with patch.dict(os.environ, {"CLIP_TRAIN_DATA": "ignored", "CLIP_VAL_DATA": "ignored"}), \
                patch.object(train.native, "main", return_value="trained") as native:
            self.assertEqual(train.main(supplied), "trained")
        arguments = native.call_args.args[0]
        self.assertEqual(arguments[-len(supplied):], supplied)
        args = parse_args(arguments)
        self.assertEqual(args.model, "RN50")
        self.assertEqual(args.csv_separator, ",")
        self.assertEqual(args.csv_img_key, "filepath")
        self.assertEqual(args.csv_caption_key, "title")
        self.assertIsNone(args.resume)
        self.assertIsNone(args.val_data)
        self.assertIsNone(args.name)
        self.assertEqual(args.batch_size, 64)
        self.assertEqual(args.accum_freq, 8)
        self.assertEqual(args.epochs, 32)

    def test_unset_recipe_fields_are_native_defaults_and_no_data_is_assumed(self):
        with patch.object(train.native, "main") as native:
            train.main([])
        args = parse_args(native.call_args.args[0])
        expected = parse_args(["--model", "RN50"])
        for field in ("batch_size", "epochs", "lr", "wd", "warmup", "lr_scheduler",
                      "grad_clip_norm", "workers", "device", "precision", "seed",
                      "save_frequency", "save_most_recent", "resume", "train_data", "val_data"):
            self.assertEqual(getattr(args, field), getattr(expected, field), field)

    def test_resume_requires_explicit_cli_request(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run" / "checkpoints" / "epoch_latest.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            args = ["--logs", directory, "--name", "run"]
            with patch.object(train.native, "main") as native:
                train.main(args)
                self.assertIsNone(parse_args(native.call_args.args[0]).resume)
                train.main(args + ["--resume", "latest"])
                self.assertEqual(parse_args(native.call_args.args[0]).resume, "latest")

    def test_dropout_requires_persistent_named_recipe_and_rejects_unsupported_modes(self):
        with patch.object(train.native, "main") as native:
            with self.assertRaisesRegex(ValueError, "explicit --name"):
                train.main(["--mc-dropout", "0.1"])
            with self.assertRaisesRegex(ValueError, "enabled --logs"):
                train.main(["--mc-dropout", "0.1", "--name", "mc", "--logs", "none"])
            with tempfile.TemporaryDirectory() as directory:
                common = ["--mc-dropout", "0.1", "--name", "mc", "--logs", directory]
                with self.assertRaisesRegex(ValueError, "from scratch"):
                    train.main(common + ["--pretrained", "openai"])
                with patch.dict(os.environ, {"WORLD_SIZE": "2"}):
                    with self.assertRaisesRegex(ValueError, "single GPU/process"):
                        train.main(common)
            native.assert_not_called()
