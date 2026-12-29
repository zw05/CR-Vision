import unittest
from importlib.util import find_spec

HAS_VISION = find_spec("numpy") and find_spec("PIL")
if HAS_VISION:
    from PIL import Image, ImageDraw

    from vision.elixir import ElixirReader


@unittest.skipUnless(HAS_VISION, "optional vision dependencies")
class Elixir(unittest.TestCase):
    def setUp(self):
        self.filled = (195, 60, 224)
        self.empty = (35, 29, 53)
        self.reader = ElixirReader(self.filled, self.empty)

    def bar(self, level, width=200):
        image = Image.new("RGB", (width, 12), self.empty)
        image.paste(self.filled, (0, 0, round(width * level / 10), image.height))
        return image

    def test_zero_fractional_full_and_rounding(self):
        for level, expected in [(0, 0), (2.35, 2.35), (4.95, 5), (6.5, 6.5), (10, 10)]:
            with self.subTest(level=level):
                self.assertEqual(self.reader.read(self.bar(level)),
                                 dict(value=expected, confidence=1, missing_reason=None))

    def test_separators_highlights_and_color_drift(self):
        for level in range(11):
            image = self.bar(level)
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 199, 2), fill="white")
            for x in range(20, 200, 20):
                draw.rectangle((x-1, 0, x+1, 11), fill="black" if x % 40 else self.empty)
            image = image.point(lambda v: int(v * .95))
            for width in (117, 200, 370):
                with self.subTest(level=level, width=width):
                    result = self.reader.read(image.resize((width, 14)))
                    self.assertEqual(result["value"], level)
                    self.assertGreater(result["confidence"], .7)
                    self.assertLess(result["confidence"], 1)

    def test_unrecognized_reversed_and_obscured(self):
        hidden = self.bar(5)
        hidden.paste("white", (90, 0, 110, 12))
        for image in (Image.new("RGB", (200, 12), "black"), self.bar(5, 20),
                      Image.new("RGB", (200, 12), (115, 44, 139)),
                      self.bar(4).transpose(Image.Transpose.FLIP_LEFT_RIGHT), hidden):
            result = self.reader.read(image)
            self.assertIsNone(result["value"])
            self.assertEqual(result["confidence"], 0)
            self.assertTrue(result["missing_reason"])

    def test_invalid_calibration(self):
        for color in ([35, 30, 51], [], [True, 4, 2], [0, 0, 256], [0, 0, -1], None):
            with self.assertRaises(ValueError):
                ElixirReader(color, self.empty)
