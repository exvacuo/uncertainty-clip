"""The project entrypoint preserves native recipe choices and explicit resume."""

import os
import runpy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from open_clip_train.params import parse_args
from uncertainty_clip import train


class TrainingEntrypointTests(unittest.TestCase):
    def test_cli_propagates_native_exit_status(self):
        for status in (None, -1):
            with self.subTest(status=status), patch.object(train.native, "main", return_value=status), \
                    patch("sys.argv", ["train"]):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(train.__file__, run_name="__main__")
                self.assertEqual(result.exception.code, status)

    def dataset(self, directory, names=None, samples=12):
        root = Path(directory)
        names = names or ["cc12m-train-0000.tar", "cc12m-train-0001.tar"]
        (root / "manifests").mkdir(exist_ok=True)
        manifest = {"shards": names, "samples": samples,
                    "openclip_args": ["--train-data", "/old/location", "--lr", "100"]}
        (root / "manifests/dataset.json").write_text(json.dumps(manifest))
        for name in names:
            if "/" not in name:
                (root / name).touch()
        return root

    def test_data_directory_infers_portable_paths_count_and_native_auto(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.dataset(directory)
            with patch.object(train.native, "main") as native:
                train.main(["--data-dir", str(root), "--val-data", "validation.csv"])
            args = parse_args(native.call_args.args[0])
            self.assertEqual(args.dataset_type, "auto")
            self.assertEqual(args.val_data, "validation.csv")
            self.assertEqual(args.train_data, str(root.resolve() / "cc12m-train-{0000..0001}.tar"))
            self.assertEqual(args.train_num_samples, 12)
            self.assertEqual(args.lr, parse_args(["--model", "RN50"]).lr)
            self.dataset(directory, ["one.tar", "three.tar"], samples=5)
            inputs = train.manifest_inputs(root)
            self.assertEqual(inputs[1], "::".join(str(root.resolve() / name) for name in ("one.tar", "three.tar")))
            self.assertEqual(inputs[-1], "5")

    def test_data_directory_rejects_conflicts_missing_files_and_bad_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.dataset(directory)
            with patch.object(train.native, "main") as native:
                for extra in (["--train-data", "other.tar"], ["--train-num-samples=12"]):
                    with self.assertRaisesRegex(ValueError, "cannot be combined"):
                        train.main(["--data-dir", str(root), *extra])
                (root / "cc12m-train-0000.tar").unlink()
                with self.assertRaisesRegex(ValueError, "Missing shard"):
                    train.main(["--data-dir", str(root)])
                for count in (True, 0, -2, 1.5, "12"):
                    self.dataset(directory, samples=count)
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        train.main(["--data-dir", str(root)])
                manifest = root / "manifests/dataset.json"
                for names in (["../escape.tar"], ["a.tar", "a.tar"], ["pipe:command.tar"], []):
                    manifest.write_text(json.dumps({"samples": 12, "shards": names}))
                    with self.assertRaisesRegex(ValueError, "unique safe"):
                        train.main(["--data-dir", str(root)])
                native.assert_not_called()

    def test_explicit_webdataset_cannot_force_csv_validation_reader(self):
        with patch.object(train.native, "main") as native:
            with self.assertRaisesRegex(ValueError, "--dataset-type auto"):
                train.main(["--train-data", "train.tar", "--dataset-type", "webdataset", "--val-data", "val.csv"])
            native.assert_not_called()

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
                for environment in ({"SLURM_NTASKS": "2"}, {"PMI_SIZE": "2"},
                                    {"OMPI_COMM_WORLD_SIZE": "2"}):
                    with patch.dict(os.environ, environment, clear=True):
                        with self.assertRaisesRegex(ValueError, "single GPU/process"):
                            train.main(common)
                with self.assertRaisesRegex(ValueError, "single GPU/process"):
                    train.main(common + ["--horovod"])
            native.assert_not_called()

    def test_mc_accumulation_warns_without_changing_explicit_native_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(train.native, "main") as native, self.assertLogs(level="WARNING") as logs:
                train.main(["--mc-dropout", "0.1", "--logs", directory, "--name", "mc", "--accum-freq", "8"])
            self.assertEqual(parse_args(native.call_args.args[0]).accum_freq, 8)
            self.assertIn("fresh dropout masks", " ".join(logs.output))
