"""Exercise the fixed production launcher without loading data or a GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from open_clip_train.params import parse_args


REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts/train_cc12m.sh"


class TrainingRecipeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.capture = self.root / "command.json"
        self.stub = self.root / "python-stub"
        self.stub.write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "from pathlib import Path\n"
            "Path(os.environ['COMMAND_CAPTURE']).write_text(json.dumps({'args': sys.argv[1:], 'cwd': os.getcwd()}))\n")
        self.stub.chmod(0o755)
        self.environment = dict(os.environ, CLIP_PYTHON=str(self.stub),
                                COMMAND_CAPTURE=str(self.capture))

    def launch(self, *arguments, environment=None):
        return subprocess.run(["/bin/bash", str(LAUNCHER), *arguments], cwd=self.root,
                              env=self.environment if environment is None else environment,
                              text=True, capture_output=True)

    def native_arguments(self, command):
        self.assertEqual(command[:2], ["-m", "uncertainty_clip.train"])
        arguments = command[2:]
        self.assertIn("--diagnostics", arguments)
        arguments.remove("--diagnostics")
        index = arguments.index("--coco-val")
        arguments[index] = "--val-data"  # project option; native parser receives holdout TARs instead
        index = arguments.index("--data-dir")
        data_dir = arguments[index + 1]
        return parse_args(arguments[:index] + arguments[index + 2:]), data_dir

    def test_fixed_recipe_and_allowed_run_options_reach_native_parser(self):
        result = self.launch("--data-dir", "data/cc12m with spaces", "--coco-val=coco/karpathy-val.json",
                             "--name", "baseline-43", "--seed=43", "--logs", "runs/final",
                             "--resume=latest")
        self.assertEqual(result.returncode, 0, result.stderr)
        captured = json.loads(self.capture.read_text())
        self.assertEqual(captured["cwd"], str(REPO))
        args, data_dir = self.native_arguments(captured["args"])
        self.assertEqual(data_dir, "data/cc12m with spaces")
        expected = dict(model="RN50-quickgelu", dataset_type="auto", epochs=32,
                        batch_size=1024, accum_freq=1, workers=8, opt="adamw",
                        lr=5e-4, wd=0.1, beta1=0.9, beta2=0.999, eps=1e-8,
                        warmup=10000, lr_scheduler="cosine", device="cuda", precision="amp",
                        seed=43, save_frequency=1, save_most_recent=True, val_frequency=1,
                        val_data="coco/karpathy-val.json", name="baseline-43", logs="runs/final",
                        resume="latest")
        for field, value in expected.items():
            self.assertEqual(getattr(args, field), value, field)
        self.assertIn("tensorboard", args.report_to)

    def test_default_runner_uses_locked_uv_and_no_automatic_resume(self):
        uv = self.root / "uv"
        uv.write_bytes(self.stub.read_bytes())
        uv.chmod(0o755)
        environment = dict(self.environment)
        environment.pop("CLIP_PYTHON")
        environment["PATH"] = str(self.root) + os.pathsep + os.environ.get("PATH", "")
        result = self.launch("--data-dir=datasets/cc12m", "--coco-val", "karpathy-val.json",
                             "--name=baseline-42", environment=environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = json.loads(self.capture.read_text())["args"]
        self.assertEqual(command[:3], ["run", "--locked", "python"])
        args, _ = self.native_arguments(command[3:])
        self.assertEqual(args.seed, 42)
        self.assertIsNone(args.resume)

    def test_rejects_dropout_and_recipe_overrides_before_running_python(self):
        required = ["--data-dir", "dataset", "--coco-val", "karpathy-val.json", "--name", "run"]
        for override in (["--mc-dropout", "0.1"], ["--mc-dropout=0"], ["--epochs=1"],
                         ["--batch-size", "128"], ["--accum-freq=8"], ["--lr", "100"],
                         ["--model=ViT-B-32"], ["--dataset-resampled"], ["--pretrained=openai"],
                         ["--seed=44"], ["--", "--epochs", "1"]):
            with self.subTest(override=override):
                result = self.launch(*required, *override)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.capture.exists())

    def test_required_values_and_missing_options_fail_before_execution(self):
        for arguments in ([], ["--data-dir", "dataset"],
                          ["--data-dir", "dataset", "--coco-val", "karpathy-val.json"],
                          ["--data-dir=", "--coco-val=val.csv", "--name=run"],
                          ["--data-dir", "--coco-val", "karpathy-val.json", "--name", "run"],
                          ["--data-dir", "dataset", "--coco-val", "karpathy-val.json", "--name"]):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.launch(*arguments).returncode, 2)
                self.assertFalse(self.capture.exists())

    def test_help_requires_no_runner_or_dataset(self):
        environment = dict(self.environment, CLIP_PYTHON="/nonexistent/python")
        for option in ("--help", "-h"):
            result = self.launch(option, environment=environment)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("cc12m-rn50-baseline-v2", result.stdout)
            self.assertIn("96 GB", result.stdout)
            self.assertFalse(self.capture.exists())
