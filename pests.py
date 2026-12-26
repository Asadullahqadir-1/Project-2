"""Reads the photos, and the network that names the pest on them."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = 64
PHOTOS = {".jpg", ".jpeg", ".png", ".webp"}


def prepare(photo) -> np.ndarray:
    """A photo (a file or a Pillow image) as the network needs it: upright, in colour and 64 x 64."""
    image = photo if isinstance(photo, Image.Image) else Image.open(photo)
    # Phones save a photo sideways, with a note on how to turn it
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def read_folder(folder, names=None):
    """The photos in a folder with one subfolder for each pest: images, labels and the names of the pests.

    Give `names` for the validation and test photos, so that a number means the same pest everywhere.
    """
    folder = Path(folder)
    found = sorted(sub.name for sub in folder.iterdir() if sub.is_dir())
    names = names or found
    if unknown := set(found) - set(names):
        raise ValueError(f"{folder} has pests that are not in the training photos: {', '.join(sorted(unknown))}")

    images, labels = [], []
    for name in found:
        for file in sorted((folder / name).iterdir()):
            if file.suffix.lower() not in PHOTOS:
                continue
            try:
                images.append(prepare(file))
            except OSError as error:
                print(f"Skipped {file}: {error}")
                continue
            labels.append(names.index(name))
    if not images:
        raise ValueError(f"No photos in the subfolders of {folder}")
    return np.stack(images), np.array(labels), names
