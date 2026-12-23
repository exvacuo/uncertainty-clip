"""Prepare official-shaped validation archives locally; preserve labels and bytes."""

import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

from PIL import Image
from torchvision.datasets import ImageFolder


spec = importlib.util.spec_from_file_location('imagenet_setup', Path(__file__).resolve().parents[1] / 'scripts/data/setup_imagenet.py')
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class ImageNetSetupTests(unittest.TestCase):
    def fixture(self, path, conflict=False):
        image = io.BytesIO()
        Image.new('RGB', (12, 12), 'orange').save(image, format='JPEG')
        with zipfile.ZipFile(path, 'w') as archive:
            for i in range(1, 5):
                key = f'ILSVRC2012_val_{i:08d}'
                wnid = 'n01440764' if i < 3 else 'n01443537'
                extra = '<object><name>n99999999</name></object>' if conflict and i == 1 else ''
                archive.writestr(f'ILSVRC/Annotations/CLS-LOC/val/{key}.xml',
                    f'<annotation><object><name>{wnid}</name></object>{extra}</annotation>')
                archive.writestr(f'ILSVRC/Data/CLS-LOC/val/{key}.JPEG', image.getvalue())
            archive.writestr('ILSVRC/Data/CLS-LOC/train/n01440764/train.JPEG', b'not selected')
        return image.getvalue()

    def test_extracts_only_validation_with_native_class_order_and_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'source.zip'
            payload = self.fixture(archive)
            data = root / 'data'
            report = setup.prepare_validation(archive, data, workers=2, classes=2, per_class=2)
            self.assertEqual(report['samples'], 4)
            dataset = ImageFolder(data / 'val')
            self.assertEqual(dataset.classes, ['n01440764', 'n01443537'])
            self.assertEqual(dataset.targets, [0, 0, 1, 1])
            self.assertTrue(all(Path(path).read_bytes() == payload for path, _ in dataset.samples))
            self.assertFalse((data / 'train').exists())
            self.assertEqual(setup.prepare_validation(archive, data, classes=2, per_class=2), report)
            Path(dataset.samples[0][0]).write_bytes(b'truncated')
            with self.assertRaisesRegex(ValueError, 'Existing image differs'):
                setup.prepare_validation(archive, data, classes=2, per_class=2)

    def test_ambiguous_annotation_and_incomplete_distribution_fail_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'bad.zip'
            self.fixture(archive, conflict=True)
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                setup.prepare_validation(archive, root / 'data', classes=2, per_class=2)
            self.assertFalse((root / 'data').exists())
            self.fixture(archive)
            with self.assertRaisesRegex(ValueError, 'complete validation'):
                setup.prepare_validation(archive, root / 'data', classes=1000, per_class=50)
            self.assertFalse((root / 'data').exists())
