"""Check that src packaging and relocated data commands work outside the repo."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ProjectLayoutTests(unittest.TestCase):
    def test_installed_package_imports_without_repository_on_pythonpath(self):
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-c", "import uncertainty_clip; print(uncertainty_clip.__file__)"],
                cwd=directory, env=environment, check=True, capture_output=True, text=True,
            )
        self.assertEqual(Path(result.stdout.strip()).resolve(),
                         ROOT / "src" / "uncertainty_clip" / "__init__.py")

    def test_downloader_dry_run_keeps_repository_default_from_another_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "data" / "setup_coco.py"), "--dry-run"],
                cwd=directory, check=True, capture_output=True, text=True,
            )
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertIn(f"COCO dataset root: {ROOT / 'data' / 'coco'}", result.stdout)
        self.assertIn("annotations_trainval2017.zip", result.stdout)
        self.assertIn(str(ROOT / "data/coco/manifests/train.csv"), result.stdout)


if __name__ == "__main__":
    unittest.main()
