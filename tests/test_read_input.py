import os
import sys
import types
import unittest

import numpy as np


def _load_read_input_helpers():
    """Import read_input with lightweight stubs so unit tests run without TensorFlow 1.x installed."""
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.image = types.SimpleNamespace(ResizeMethod=types.SimpleNamespace(BILINEAR=0))
    fake_tf.data = types.SimpleNamespace(AUTOTUNE=-1)

    fake_cv2 = types.ModuleType("cv2")
    fake_config = types.ModuleType("config")
    fake_config.debug = True
    fake_config.shuffle_buffer_size = 2000
    fake_config.image_size = 224
    fake_config.image_resize_method = 0

    saved = {k: sys.modules.get(k) for k in ("tensorflow", "cv2", "config", "read_input")}
    try:
        sys.modules["tensorflow"] = fake_tf
        sys.modules["cv2"] = fake_cv2
        sys.modules["config"] = fake_config
        sys.modules.pop("read_input", None)
        import read_input  # noqa: E402
        return read_input
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class TestReadInputHelpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        if cls.repo_root not in sys.path:
            sys.path.insert(0, cls.repo_root)
        cls.read_input = _load_read_input_helpers()

    def test_is_jpeg_detects_real_jpeg_and_rejects_png(self):
        jpeg_path = os.path.join(self.repo_root, "vgg", "test_data", "puzzle.jpeg")
        png_path = os.path.join(self.repo_root, "images", "1.png")
        self.assertTrue(self.read_input.is_jpeg(jpeg_path))
        self.assertFalse(self.read_input.is_jpeg(png_path))
        self.assertFalse(self.read_input.is_jpeg(os.path.join(self.repo_root, "nonexistent.jpg")))

    def test_is_grayscale_image(self):
        gray_2d = np.zeros((4, 4), dtype=np.uint8)
        gray_3d = np.full((4, 4, 3), 128, dtype=np.uint8)
        color_3d = np.zeros((4, 4, 3), dtype=np.uint8)
        color_3d[0, 0] = [10, 20, 30]

        self.assertTrue(self.read_input.is_grayscale_image(None))
        self.assertTrue(self.read_input.is_grayscale_image(gray_2d))
        self.assertTrue(self.read_input.is_grayscale_image(gray_3d))
        self.assertFalse(self.read_input.is_grayscale_image(color_3d))

    def test_init_file_path_finds_test_jpegs(self):
        test_dir = os.path.join(self.repo_root, "vgg", "test_data")
        paths = self.read_input.init_file_path(test_dir)
        self.assertEqual(len(paths), 2)
        self.assertTrue(all(p.endswith(".jpeg") for p in paths))


if __name__ == "__main__":
    unittest.main()
