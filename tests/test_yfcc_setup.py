"""Check YFCC setup, retries, caption provenance and archived relative paths."""

import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/data/setup_yfcc15m.py"
spec = importlib.util.spec_from_file_location("yfcc_setup", SCRIPT)
yfcc_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(yfcc_setup)


class YfccSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.data = self.root / "yfcc"
        self.metadata = self.root / "metadata.csv"
        with self.metadata.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("photoid", "downloadurl", "title", "description", "licenseurl"))
            writer.writeheader()
            for i in (1, 2):
                writer.writerow(dict(photoid=str(i), downloadurl=f"https://farm1.staticflickr.com/{i}.jpg",
                                     title="<b>Lake &amp; hills</b>", description="a lake\nwith hills",
                                     licenseurl="https://example.com/license"))
        buffer = io.BytesIO()
        Image.new("RGB", (256, 256)).save(buffer, format="JPEG")
        self.payload = buffer.getvalue()

    def run_setup(self, *args):
        return yfcc_setup.main(["--data-dir", str(self.data), "--metadata", str(self.metadata),
                                "--workers", "1", *args])

    def test_download_prepare_and_offline_rerun_with_multiline_captions(self):
        with patch.object(yfcc_setup, "urlopen", side_effect=lambda *a, **k: io.BytesIO(self.payload)) as download:
            self.assertEqual(self.run_setup(), 0)
        self.assertEqual(download.call_count, 2)
        manifest = self.data / "manifests/train.csv"
        before = manifest.read_bytes()
        with patch.object(yfcc_setup, "urlopen", side_effect=AssertionError("Offline mode must not request images")):
            self.assertEqual(self.run_setup("--skip-download"), 0)
        self.assertEqual(manifest.read_bytes(), before)
        with manifest.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(Path(r["filepath"]).is_file() for r in rows))
        self.assertTrue(all(r["title"] in ("Lake & hills", "a lake with hills") for r in rows))
        self.assertEqual(json.loads(manifest.with_suffix(".json").read_text())["accepted"], 2)

    def test_requested_count_failure_preserves_previous_manifest_and_retries_cache(self):
        with patch.object(yfcc_setup, "urlopen", side_effect=lambda *a, **k: io.BytesIO(self.payload)):
            self.assertEqual(self.run_setup("--count", "1"), 0)
        manifest = self.data / "manifests/train.csv"
        before = manifest.read_bytes()
        with patch.object(yfcc_setup, "urlopen", side_effect=OSError("unavailable")):
            self.assertEqual(self.run_setup("--count", "2"), 1)
        self.assertEqual(manifest.read_bytes(), before)
        with patch.object(yfcc_setup, "urlopen", side_effect=lambda *a, **k: io.BytesIO(self.payload)) as retry:
            self.assertEqual(self.run_setup("--count", "2"), 0)
        self.assertEqual(retry.call_count, 1)

    def test_portable_manifest_uses_paths_relative_to_dataset_root(self):
        output = self.data / "manifest.csv"
        with patch.object(yfcc_setup, "urlopen", side_effect=lambda *a, **k: io.BytesIO(self.payload)):
            self.assertEqual(self.run_setup("--relative-paths", "--output", str(output)), 0)
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["filepath"], "images/1.jpg")
        self.assertEqual(json.loads(output.with_suffix(".json").read_text())["caption_source"], "original")

    def test_original_metadata_uses_hugging_face_download_cache(self):
        import huggingface_hub

        destination = self.data / ".downloads/yfcc15m.csv"
        with patch.object(huggingface_hub, "hf_hub_download") as download:
            yfcc_setup.fetch_metadata(destination)
        download.assert_called_once_with(repo_id="mehdidc/yfcc15m", repo_type="dataset",
                                         revision="7ef74d0624efc36c16fe3b82aa5438f7c7260706",
                                         filename="yfcc15m.csv", local_dir=destination.parent)

    def test_dry_run_does_not_create_files_or_download(self):
        output = self.root / "manifests"
        with patch.object(yfcc_setup, "fetch_metadata", side_effect=AssertionError("No download")), \
                patch.object(yfcc_setup, "urlopen", side_effect=AssertionError("No download")):
            self.assertEqual(yfcc_setup.main(["--data-dir", str(self.data), "--dry-run",
                                              "--manifest-dir", str(output)]), 0)
        self.assertFalse(self.data.exists())
        self.assertFalse(output.exists())

    def test_custom_manifest_directory(self):
        output = self.root / "manifests"
        with patch.object(yfcc_setup, "urlopen", side_effect=lambda *a, **k: io.BytesIO(self.payload)):
            self.assertEqual(self.run_setup("--manifest-dir", str(output)), 0)
        with (output / "train.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual(json.loads((output / "train.json").read_text())["accepted"], 2)
        self.assertFalse((self.data / "manifests").exists())

    def test_manifest_flags_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit) as error:
            self.run_setup("--dry-run", "--manifest-dir", "new", "--output", "old.csv")
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
