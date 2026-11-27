"""Tests for the CUB-200-2011 loader (R11), using tiny fake data instead of the real dataset."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from clip_lab.config import ConfigurationError
from clip_lab.datasets import load_benchmark, make_cub_split, read_split_flags

CLASS_FOLDERS = ["001.Red_Bird", "002.Blue_Jay", "003.Green_Finch"]
IMAGES_PER_CLASS = 10
TRAIN_PER_CLASS = 6  # images 0..5 are train, 6..9 are test -> 18 train, 12 test


def _make_fake_cub(dataset_root):
    """Build a tiny CUB-shaped dataset: 3 classes x 10 grayscale 8x8 images."""
    image_lines, split_lines = [], []
    image_id = 0
    for folder in CLASS_FOLDERS:
        bird = folder.split(".", 1)[1]
        for number in range(IMAGES_PER_CLASS):
            image_id += 1
            relative = f"{folder}/{bird}_{number:04d}.jpg"
            path = dataset_root / "images" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            # Grayscale on purpose: the loader must still return RGB images.
            Image.new("L", (8, 8), color=number * 20).save(path)
            image_lines.append(f"{image_id} {relative}")
            split_lines.append(f"{image_id} {1 if number < TRAIN_PER_CLASS else 0}")
    (dataset_root / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (dataset_root / "train_test_split.txt").write_text("\n".join(split_lines) + "\n", encoding="utf-8")


class FakeCubTestCase(unittest.TestCase):
    """Gives every test a fresh fake CUB under self.root."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self.root = self.data_dir / "FAKE_CUB"
        _make_fake_cub(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def config(self, **overrides):
        config = {
            "dataset": "fake_cub",
            "loader": "image_folder",
            "source": "unit test",
            "version": "1",
            "data_dir": str(self.data_dir),
            "image_folder": {"root_subdir": "FAKE_CUB"},
            "train_split": "train",
            "test_split": "test",
            "validation_fraction": 1 / 3,  # 6 train images per class -> 2 validation images per class
            "seed": 42,
            # Deliberately NOT the folder order, so label numbers must follow this list.
            "class_names": ["Green Finch", "Red Bird", "Blue Jay"],
        }
        config.update(overrides)
        return config


class TestReadSplitFlags(unittest.TestCase):

    def test_joins_by_image_id_not_line_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images.txt").write_text(
                "1 001.A/a1.jpg\n"
                "2 001.A/a2.jpg\n"
                "3 002.B/b1.jpg\n",
                encoding="utf-8",
            )
            # Ids are deliberately out of order: joining by line position would give wrong flags.
            (root / "train_test_split.txt").write_text("3 1\n1 0\n2 1\n", encoding="utf-8")

            self.assertEqual(
                read_split_flags(root),
                {"001.A/a1.jpg": False, "001.A/a2.jpg": True, "002.B/b1.jpg": True},
            )

    def test_skips_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images.txt").write_text("1 001.A/a1.jpg\n\n", encoding="utf-8")
            (root / "train_test_split.txt").write_text("\n1 1\n", encoding="utf-8")

            self.assertEqual(read_split_flags(root), {"001.A/a1.jpg": True})


class TestMakeCubSplit(FakeCubTestCase):

    def test_missing_official_image_is_rejected(self):
        next((self.root / "images").rglob("*.jpg")).unlink()
        with self.assertRaisesRegex(ValueError, "Missing official CUB"):
            make_cub_split(self.root, "train")

    def test_malformed_metadata_is_rejected(self):
        paths = {name: self.root / name for name in ("images.txt", "train_test_split.txt")}
        original = {name: path.read_text() for name, path in paths.items()}
        bad = [
            ("images.txt", original["images.txt"] + original["images.txt"].splitlines()[0] + "\n"),
            ("images.txt", original["images.txt"].replace("2 001.Red_Bird/Red_Bird_0001.jpg",
                                                           "2 001.Red_Bird/Red_Bird_0000.jpg")),
            ("train_test_split.txt", original["train_test_split.txt"].replace("1 1\n", "1 2\n", 1)),
            ("train_test_split.txt", original["train_test_split.txt"] + "31 1\n"),
            ("train_test_split.txt", "\n".join(original["train_test_split.txt"].splitlines()[1:])),
        ]
        for filename, value in bad:
            with self.subTest(filename=filename, value=value[:40]):
                for name, path in paths.items():
                    path.write_text(original[name])
                paths[filename].write_text(value)
                with self.assertRaises(ValueError):
                    read_split_flags(self.root)

    def test_split_sizes(self):
        self.assertEqual(len(make_cub_split(self.root, "train")), 18)
        self.assertEqual(len(make_cub_split(self.root, "test")), 12)

    def test_class_names_are_cleaned(self):
        self.assertEqual(make_cub_split(self.root, "train").classes, ["Red Bird", "Blue Jay", "Green Finch"])

    def test_grayscale_images_are_returned_as_rgb(self):
        image, label = make_cub_split(self.root, "train")[0]
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(label, 0)

    def test_unlisted_image_is_rejected(self):
        Image.new("L", (8, 8)).save(self.root / "images" / "001.Red_Bird" / "extra.jpg")
        with self.assertRaises(ValueError):
            make_cub_split(self.root, "train")

    def test_bad_class_folder_name_is_rejected(self):
        (self.root / "images" / "Red_Bird_without_number").mkdir()
        Image.new("L", (8, 8)).save(self.root / "images" / "Red_Bird_without_number" / "x.jpg")
        with self.assertRaises(ValueError):
            make_cub_split(self.root, "train")

    def test_unknown_split_is_rejected(self):
        with self.assertRaises(ValueError):
            make_cub_split(self.root, "validation")


class TestLoadBenchmarkCub(FakeCubTestCase):

    def test_validation_is_stratified_and_test_is_complete(self):
        validation = load_benchmark(self.config(), "validation")
        test = load_benchmark(self.config(), "test")
        self.assertEqual(len(validation.targets), 6)
        self.assertEqual(np.bincount(validation.targets).tolist(), [2, 2, 2])
        self.assertEqual(len(test.targets), 12)

    def test_no_image_in_both_validation_and_test(self):
        validation = load_benchmark(self.config(), "validation")
        test = load_benchmark(self.config(), "test")
        self.assertEqual(set(validation.item_ids) & set(test.item_ids), set())

    def test_same_seed_gives_same_validation(self):
        first = load_benchmark(self.config(), "validation")
        second = load_benchmark(self.config(), "validation")
        other_seed = load_benchmark(self.config(seed=7), "validation")
        self.assertEqual(first.item_ids, second.item_ids)
        self.assertNotEqual(first.item_ids, other_seed.item_ids)

    def test_labels_follow_config_order(self):
        expected = {"003.Green_Finch": 0, "001.Red_Bird": 1, "002.Blue_Jay": 2}
        bundle = load_benchmark(self.config(), "test")
        for item_id, target in zip(bundle.item_ids, bundle.targets):
            folder = item_id.split(":", 1)[1].split("/")[0]  # "fake_cub:001.Red_Bird/..." -> "001.Red_Bird"
            self.assertEqual(target, expected[folder], item_id)

    def test_loader_keeps_images_labels_and_ids_in_order(self):
        bundle = load_benchmark(self.config(), "test", batch_size=5)
        seen_ids, seen_targets = [], []
        for images, targets, item_ids in bundle.loader:
            self.assertTrue(all(image.mode == "RGB" for image in images))
            seen_ids.extend(item_ids)
            seen_targets.extend(targets.tolist())
        self.assertEqual(seen_ids, bundle.item_ids)
        self.assertEqual(seen_targets, bundle.targets.tolist())

    def test_wrong_class_name_in_config_is_rejected(self):
        config = self.config(class_names=["Green Finch", "Red Bird", "Blue Jaybird"])
        with self.assertRaises(ConfigurationError):
            load_benchmark(config, "test")


if __name__ == "__main__":
    unittest.main()
