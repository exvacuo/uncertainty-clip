"""Check shared setup interfaces using dry runs; no network or data downloads."""

from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/data" / f"setup_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DatasetCliTests(unittest.TestCase):
    def test_shared_flags_have_same_dry_run_and_directory_semantics(self):
        hooks = {"coco": "prepare_archive", "yfcc15m": "fetch_metadata", "cc12m": "read_url_json", "imagenet": "prepare_validation"}
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for name, hook in hooks.items():
                with self.subTest(dataset=name):
                    module = load(name)
                    dataset, manifests = base / name, base / (name + "-manifests")
                    output = io.StringIO()
                    with patch.object(module, hook, side_effect=AssertionError("dry run used network")), redirect_stdout(output):
                        status = module.main(["--data-dir", str(dataset), "--manifest-dir", str(manifests),
                                              "--workers", "1", "--skip-download", "--dry-run"])
                    self.assertEqual(status, 0)
                    self.assertIn(str(manifests), output.getvalue())
                    self.assertFalse(dataset.exists())
                    self.assertFalse(manifests.exists())

    def test_unknown_abbreviated_flags_are_rejected(self):
        for name in ("coco", "yfcc15m", "cc12m", "imagenet"):
            with self.subTest(dataset=name), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                load(name).main(["--work", "1", "--dry-run"])
            self.assertEqual(error.exception.code, 2)

    def test_imagenet_requires_a_local_archive_without_network_or_side_effects(self):
        module = load("imagenet")
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as output:
            path = Path(temporary) / "imagenet"
            self.assertEqual(module.main(["--data-dir", str(path), "--dry-run"]), 0)
            self.assertFalse(path.exists())
            self.assertIn("50,000 images / 1,000 classes", output.getvalue())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                module.main(["--data-dir", str(path)])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
