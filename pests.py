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


def build(count: int):
    """The network of the notebook. Its first layers turn and mirror the training photos, so that it
    learns the insect and not the exact photo. They do nothing when a pest is named."""
    from tensorflow import keras  # here, because loading it takes some seconds

    layers = keras.layers
    model = keras.Sequential([
        keras.Input((SIZE, SIZE, 3)),
        layers.Rescaling(1 / 255),
        layers.RandomFlip(),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(count, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def save(model, names, folder) -> None:
    """The names belong to the model: without them it can only answer with a number."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.save(folder / "pests.keras")
    (folder / "names.json").write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")


def load(folder):
    from tensorflow import keras

    folder = Path(folder)
    if not (folder / "pests.keras").exists():
        raise FileNotFoundError(f"There is no model in {folder}. Train one first: python train.py")
    names = json.loads((folder / "names.json").read_text(encoding="utf-8"))
    return keras.models.load_model(folder / "pests.keras"), names


def guess(model, names, photo, most=3) -> list[tuple[str, float]]:
    """The most likely pests, each with how sure the network is, from 0 to 1."""
    chances = model.predict(prepare(photo)[None], verbose=0)[0]
    return [(names[i], float(chances[i])) for i in np.argsort(chances)[::-1][:most]]
