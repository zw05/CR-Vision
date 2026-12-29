"""Match calibrated card-art crops to local references, without guessing a deck slot."""
from math import sqrt
from operator import mul

from PIL import Image

from vision.observations import reading


MIN_CONTRAST = 6    # RMS luminance contrast on a 0–255 scale
MIN_SCORE = 0.86
MIN_MARGIN = 0.06   # gap to the next distinct card, not another image of the winner


def _normalized(values):
    mean = sum(values) / len(values)
    centered = [v - mean for v in values]
    norm = sqrt(sum(map(mul, centered, centered)))
    if norm < MIN_CONTRAST * sqrt(len(values)):
        return None
    return [v / norm for v in centered]


def _features(image):
    if min(image.size) < 8:
        return None
    rgb = image.convert("RGB").resize((16, 16), Image.Resampling.BILINEAR)
    gray = _normalized(rgb.convert("L").tobytes())
    if gray is None:
        return None
    # Unaffordable cards can be desaturated by the HUD.
    colors = rgb.resize((6, 6), Image.Resampling.BILINEAR)
    colorful = sum(max(p) - min(p) for p in colors.get_flattened_data()) > 12 * 36
    return gray, _normalized(colors.tobytes()) if colorful else None


def _similarity(sample, reference):
    gray, color = sample
    ref_gray, ref_color = reference
    score = sum(map(mul, gray, ref_gray))
    if color and ref_color:
        score = 0.65 * score + 0.35 * sum(map(mul, color, ref_color))
    return score


class CardReader:
    """Scores are visual similarities, not calibrated probabilities."""

    def __init__(self, templates: dict[str, list[Image.Image]]):
        if not templates:
            raise ValueError("supply card art references")
        self.references = {}
        for name, images in templates.items():
            refs = [_features(image) for image in images]
            if not isinstance(name, str) or not name.strip() or not refs or None in refs:
                raise ValueError(f"{name}: supply clear, patterned card art at least 8×8 pixels")
            self.references[name] = refs

    def read(self, crop: Image.Image):
        sample = _features(crop)
        if sample is None:
            return reading(None, 0, "insufficient card detail")
        scores = {name: max(_similarity(sample, ref) for ref in refs)
                  for name, refs in self.references.items()}
        winner = max(scores, key=scores.get)
        score = scores.pop(winner)
        if score < MIN_SCORE:
            return reading(None, 0, "unrecognized card art")
        if score - max(scores.values(), default=0) < MIN_MARGIN:
            return reading(None, 0, "ambiguous card art")
        return reading(winner, round(min(score, 1.0), 4))
