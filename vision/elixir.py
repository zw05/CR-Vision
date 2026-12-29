"""Read a tightly cropped horizontal elixir track using two calibrated colors."""
import numpy as np
from PIL import Image

from vision.observations import reading


class ElixirReader:
    def __init__(self, filled: list[int], empty: list[int]):
        for color in (filled, empty):
            if (not isinstance(color, (list, tuple)) or len(color) != 3 or
                    any(type(c) is not int or not 0 <= c <= 255 for c in color)):
                raise ValueError("expected RGB triplets with integer channels from 0 to 255")
        self.colors = np.array([filled, empty], dtype=np.float32)
        contrast = np.linalg.norm(self.colors[0] - self.colors[1])
        if contrast < 60:
            raise ValueError("sample more distinct filled and empty colors")
        # Dark track colors need tighter limits to reject unrelated blank frames.
        brightness = np.linalg.norm(self.colors, axis=1)
        self.tolerance = np.minimum(min(65, contrast * .42), np.maximum(20, brightness * .65))

    def read(self, crop: Image.Image):
        width, height = crop.size
        if width < 40 or height < 3:
            return reading(None, 0, "elixir crop too small")

        # Sample the middle of the track, away from the bevel and highlights.
        band = crop.crop((0, height // 4, width, height - height // 4))
        columns = np.median(np.asarray(band.convert("RGB"), dtype=np.float32), axis=0)
        distances = np.linalg.norm(columns[:, None] - self.colors, axis=2) / self.tolerance
        filled, empty = (distances <= 1).T

        # Ignore thin separators at cell boundaries, even if they match empty.
        x = (np.arange(width) + .5) * 10 / width
        track = np.abs(x - np.clip(np.rint(x), 1, 9)) > .08
        known = (filled | empty) & track
        if known.sum() < .75 * track.sum():
            return reading(None, 0, "elixir colors obscured or unrecognized")

        # A single left-to-right transition minimizes the wrong-color columns.
        votes = np.where(known, np.where(filled, 1, -1), 0)
        scores = np.cumsum(np.r_[0, votes])
        best = np.flatnonzero(scores == scores.max())
        errors = (filled & track).sum() - scores.max()
        if errors > .06 * known.sum() or best[-1] - best[0] > .05 * width:
            return reading(None, 0, "ambiguous elixir boundary")

        level = float(best[0] + best[-1]) * 5 / width
        if abs(level - round(level)) <= max(.06, 5 / width):
            level = round(level)
        quality = 1 - distances[known].min(axis=1).mean() / 2
        confidence = quality * (known.sum() - errors) / track.sum()
        return reading(round(level, 2), round(float(confidence), 3))
