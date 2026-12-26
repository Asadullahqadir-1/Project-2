import numpy as np
import pytest
from PIL import Image

import pests

COLOURS = {"Aphid": (40, 160, 60), "Beetle": (170, 40, 40), "Mite": (50, 60, 190)}


def draw(folder, count, colours=COLOURS):
    """Photos that are easy to tell apart: each pest has its own colour."""
    noise = np.random.default_rng(count)
    for name, colour in colours.items():
        (folder / name).mkdir(parents=True)
        for i in range(count):
            pixels = np.clip(np.array(colour) + noise.integers(-35, 35, (50, 70, 3)), 0, 255)
            Image.fromarray(pixels.astype("uint8")).save(folder / name / f"{i}.png")


def test_a_folder_becomes_images_and_labels(tmp_path):
    draw(tmp_path, 2)
    (tmp_path / "Mite" / "notes.txt").write_text("not a photo")
    (tmp_path / "Mite" / "broken.jpg").write_bytes(b"not a photo either")

    images, labels, names = pests.read_folder(tmp_path)
    assert images.shape == (6, 64, 64, 3)
    assert labels.tolist() == [0, 0, 1, 1, 2, 2]
    assert names == ["Aphid", "Beetle", "Mite"]


def test_a_number_means_the_same_pest_in_every_folder(tmp_path):
    draw(tmp_path / "some", 1, {"Mite": COLOURS["Mite"]})
    names = list(COLOURS)
    assert pests.read_folder(tmp_path / "some", names)[1].tolist() == [2]
    with pytest.raises(ValueError, match="Mite"):
        pests.read_folder(tmp_path / "some", ["Aphid"])


def test_a_folder_without_photos_is_explained(tmp_path):
    (tmp_path / "Mite").mkdir()
    with pytest.raises(ValueError, match="No photos"):
        pests.read_folder(tmp_path)


def test_a_photo_that_a_phone_saved_sideways_is_turned(tmp_path):
    photo = Image.new("RGB", (80, 40), "black")
    photo.paste("white", (0, 0, 40, 40))
    exif = Image.Exif()
    exif[0x0112] = 6  # turn it a quarter to the right
    photo.save(tmp_path / "phone.jpg", exif=exif)
    pixels = pests.prepare(tmp_path / "phone.jpg")
    assert pixels[5].mean() > 240 and pixels[-5].mean() < 15
