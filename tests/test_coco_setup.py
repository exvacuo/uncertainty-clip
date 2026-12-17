"""Exercise complete COCO setup with local archives and no external downloads."""

import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from threading import Barrier
import unittest
from unittest.mock import patch
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/data/setup_coco.py"
spec = importlib.util.spec_from_file_location("coco_setup", SCRIPT)
coco_setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coco_setup)


def archive_bytes(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


class CocoSetupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve() / "coco"
        self.archives = {}
        annotations = {}
        for source, ids in (("train", (1, 2)), ("val", (11, 12, 13))):
            images = [{"id": image_id, "file_name": f"{image_id}.jpg"} for image_id in ids]
            captions = [{"id": image_id, "image_id": image_id, "caption": f"caption {image_id}"} for image_id in ids]
            annotations[f"annotations/captions_{source}2017.json"] = json.dumps({"images": images, "annotations": captions})
            self.archives[f"{source}2017.zip"] = archive_bytes({f"{source}2017/{i}.jpg": b"fixture" for i in ids})
        self.archives["annotations_trainval2017.zip"] = archive_bytes(annotations)

    def fake_curl(self, command, **kwargs):
        self.assertEqual(command[0], "curl")
        destination = Path(command[command.index("--output") + 1])
        destination.write_bytes(self.archives[command[-1].rsplit("/", 1)[1]])

    def run_setup(self, *arguments):
        return coco_setup.main(["--data-dir", str(self.root), "--validation-size", "1", *arguments])

    def test_one_command_downloads_extracts_prepares_and_reruns_without_downloads(self):
        with patch.object(coco_setup.shutil, "which", return_value="/usr/bin/curl"), \
                patch.object(coco_setup.subprocess, "run", side_effect=self.fake_curl) as download:
            self.assertEqual(self.run_setup(), 0)
            before = {path.name: path.read_bytes() for path in (self.root / "manifests").glob("*.csv")}
            self.assertEqual(self.run_setup(), 0)
        self.assertEqual(download.call_count, 3)
        self.assertEqual(set(before), {"train.csv", "validation.csv", "test.csv"})
        for name, count in (("train", 2), ("validation", 1), ("test", 2)):
            path = self.root / "manifests" / f"{name}.csv"
            self.assertEqual(path.read_bytes(), before[path.name])
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), count)
            self.assertTrue(all(Path(row["filepath"]).is_file() for row in rows))
        self.assertEqual(len(list((self.root / ".downloads").glob("*.done"))), 3)
        self.assertFalse(list((self.root / ".downloads").glob("*.zip")))

    def test_existing_validation_only_needs_no_training_images_or_curl(self):
        self.root.mkdir()
        for filename in ("annotations_trainval2017.zip", "val2017.zip"):
            destination = self.root if filename.startswith("annotations") else self.root / "images"
            with zipfile.ZipFile(io.BytesIO(self.archives[filename])) as archive:
                archive.extractall(destination)
        with patch.object(coco_setup.shutil, "which", side_effect=AssertionError("No curl needed")), \
                patch.object(coco_setup, "prepare_archive", side_effect=AssertionError("No download allowed")):
            self.assertEqual(self.run_setup("--skip-download", "--split", "val"), 0)
        self.assertEqual({p.name for p in (self.root / "manifests").iterdir()}, {"validation.csv", "test.csv"})

    def test_validation_alias_and_custom_manifest_directory(self):
        output = self.root.parent / "manifests"
        with patch.object(coco_setup.shutil, "which", return_value="curl"), \
                patch.object(coco_setup.subprocess, "run", side_effect=self.fake_curl) as download:
            self.assertEqual(self.run_setup("--split", "validation", "--manifest-dir", str(output)), 0)
        self.assertEqual(download.call_count, 2)
        before = {p.name: p.read_bytes() for p in output.glob("*.csv")}
        self.assertEqual(set(before), {"validation.csv", "test.csv"})
        self.assertEqual(self.run_setup("--skip-download", "--split", "val",
                                        "--manifest-dir", str(output)), 0)
        self.assertEqual(before, {p.name: p.read_bytes() for p in output.glob("*.csv")})
        self.assertFalse((self.root / "manifests").exists())

    def test_archive_downloads_run_concurrently(self):
        ready = Barrier(3)

        def concurrent_curl(command, **kwargs):
            ready.wait(timeout=5)
            self.fake_curl(command, **kwargs)

        with patch.object(coco_setup.shutil, "which", return_value="curl"), \
                patch.object(coco_setup.subprocess, "run", side_effect=concurrent_curl):
            self.assertEqual(self.run_setup("--workers", "3"), 0)

    def test_dry_run_changes_no_files_and_needs_no_network(self):
        output = self.root.parent / "manifests"
        with patch.object(coco_setup, "prepare_archive", side_effect=AssertionError("No download")), \
                patch.object(coco_setup.shutil, "which", side_effect=AssertionError("No curl needed")):
            self.assertEqual(self.run_setup("--dry-run", "--split", "validation",
                                            "--manifest-dir", str(output)), 0)
        self.assertFalse(self.root.exists())
        self.assertFalse(output.exists())

    def test_manifest_flags_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit) as error:
            self.run_setup("--dry-run", "--manifest-dir", "new", "--output", "old")
        self.assertEqual(error.exception.code, 2)

    def test_missing_image_preserves_all_existing_manifests(self):
        with patch.object(coco_setup.shutil, "which", return_value="curl"), \
                patch.object(coco_setup.subprocess, "run", side_effect=self.fake_curl):
            self.assertEqual(self.run_setup(), 0)
        before = {path.name: path.read_bytes() for path in (self.root / "manifests").glob("*.csv")}
        (self.root / "images/val2017/13.jpg").unlink()
        self.assertEqual(self.run_setup("--skip-download"), 1)
        self.assertEqual({path.name: path.read_bytes() for path in (self.root / "manifests").glob("*.csv")}, before)
        self.assertFalse(list((self.root / "manifests").glob(".prepare-*")))

    def test_extra_training_pairs_use_separate_output_and_leave_coco_unchanged(self):
        with patch.object(coco_setup.shutil, "which", return_value="curl"), \
                patch.object(coco_setup.subprocess, "run", side_effect=self.fake_curl):
            self.assertEqual(self.run_setup(), 0)
        before = {p.name: p.read_bytes() for p in (self.root / "manifests").glob("*.csv")}
        supplement = self.root.parent / "yfcc"
        supplement.mkdir()
        (supplement / "extra.jpg").write_bytes(b"fixture")
        (supplement / "manifest.csv").write_text("filepath,title\nextra.jpg,extra caption\n")
        output = self.root.parent / "mixed/manifests"
        self.assertEqual(self.run_setup("--skip-download", "--output", str(output),
                                        "--extra-train-csv", str(supplement / "manifest.csv")), 0)
        with (output / "train.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[-1], {"filepath": str(supplement / "extra.jpg"), "title": "extra caption"})
        for name, payload in before.items():
            self.assertEqual((self.root / "manifests" / name).read_bytes(), payload)
        for name in ("validation.csv", "test.csv"):
            self.assertEqual((output / name).read_bytes(), before[name])


if __name__ == "__main__":
    unittest.main()
