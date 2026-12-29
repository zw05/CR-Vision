"""Synthetic thumbnail perturbations exercise matching without game assets."""
from importlib.util import find_spec
from io import BytesIO
import unittest

if find_spec("PIL"):
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
    from vision.cards import CardReader, MIN_SCORE


def art(shape, accent="#fcc34f"):
    tile = Image.new("RGB", (80, 96), "#174774")
    draw = ImageDraw.Draw(tile)
    for x in range(0, 100, 12):
        draw.line((x, 0, x-40, 96), fill="#39628b", width=3)
    if shape == "burst":
        draw.polygon([(40, 5), (49, 36), (75, 37), (55, 56), (65, 89),
                      (40, 70), (15, 89), (25, 56), (5, 37), (31, 36)], fill=accent)
    elif shape == "ring":
        draw.ellipse((6, 14, 74, 82), outline=accent, width=14)
    else:
        draw.line((6, 83, 76, 11), fill=accent, width=22)
    draw.ellipse((31, 35, 39, 44), fill="white")
    return tile


@unittest.skipUnless(find_spec("PIL"), "optional Pillow dependency")
class Cards(unittest.TestCase):
    def setUp(self):
        self.reader = CardReader({"My burst": [art("burst")], "My ring": [art("ring")]})

    def test_thumbnail_resize_grayscale_and_compression(self):
        for name in ("burst", "ring"):
            thumb = art(name).resize((30, 34)).filter(ImageFilter.GaussianBlur(0.5))
            dim = ImageEnhance.Brightness(thumb).enhance(0.47)
            buf = BytesIO()
            dim.save(buf, "JPEG", quality=42)
            for image in (thumb, Image.open(buf), dim.convert("L"), art(name).crop((2, 1, 80, 95))):
                with self.subTest(name=name, mode=image.mode):
                    result = self.reader.read(image)
                    self.assertEqual(result["value"], "My " + name)
                    self.assertGreaterEqual(result["confidence"], MIN_SCORE)
                    self.assertLessEqual(result["confidence"], 1)
                    self.assertIsNone(result["missing_reason"])

    def test_multiple_references_and_competing_cards(self):
        reader = CardReader({"Burst": [art("burst"), art("burst"), art("slash")]})
        for variant in ("burst", "slash"):
            self.assertEqual(reader.read(art(variant))["value"], "Burst")
        reader = CardReader({"Burst": [art("burst")], "Almost": [art("burst", "#ffcc55")]})
        self.assertIn("ambiguous", reader.read(art("burst"))["missing_reason"])
        green = art("burst", "#14e783")
        reader = CardReader({"Amber": [art("burst")], "Emerald": [green]})
        self.assertEqual(reader.read(green)["value"], "Emerald")
        self.assertIsNone(reader.read(green.convert("L"))["value"])

    def test_reject_occluded_unknown_or_flat_samples(self):
        occluded = art("burst")
        ImageDraw.Draw(occluded).rectangle((0, 0, 80, 48), fill="black")
        flat = Image.new("RGB", (80, 96), "#9637fa")
        for image in (occluded, art("slash"), flat, art("ring").resize((4, 4))):
            result = self.reader.read(image)
            self.assertIsNone(result["value"])
            self.assertEqual(result["confidence"], 0)
            self.assertTrue(result["missing_reason"])
        for templates in ({}, {"Blank": [flat]}, {"Empty": []}):
            with self.assertRaises(ValueError):
                CardReader(templates)
