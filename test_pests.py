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


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    from train import train

    data = tmp_path_factory.mktemp("photos")
    draw(data / "train", 40)
    draw(data / "val", 8)
    draw(data / "test", 10)
    text = train(data, data / "model", epochs=8)
    return data, text


def test_it_learns_to_tell_the_pests_apart(trained):
    data, text = trained
    print(text)
    assert "Correct: 100.0% of 30 test photos" in text
    assert "would give 33.3%" in text

    model, names = pests.load(data / "model")
    best, *others = pests.guess(model, names, data / "test" / "Beetle" / "0.png")
    assert best[0] == "Beetle"
    assert best[1] > others[0][1]


def test_missing_photos_or_model_are_explained(tmp_path):
    from train import train

    with pytest.raises(FileNotFoundError, match="train is missing"):
        train(tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError, match="Train one first"):
        pests.load(tmp_path)


def test_the_report_starts_with_the_worst_pest():
    from train import report

    text = report(np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1]), ["Aphid", "Mite"])
    assert text.splitlines()[:2] == ["   1 of   2  Mite", "   2 of   2  Aphid"]
    assert "Correct: 75.0%" in text


def test_photos_can_be_named_from_the_command_line(trained, capsys):
    from predict import main

    data, _ = trained
    photo = str(data / "test" / "Mite" / "1.png")
    assert main([photo, "--model", str(data / "model")]) == 0
    assert "1.png: Mite" in capsys.readouterr().out
    # One bad file does not stop the others
    assert main(["missing.jpg", photo, "--model", str(data / "model")]) == 1
    assert "cannot be opened" in (out := capsys.readouterr().out) and "1.png: Mite" in out


def open_page(monkeypatch, model):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PEST_MODEL", str(model))
    return AppTest.from_file("app.py", default_timeout=60).run()


def test_the_page_names_the_pest(trained, monkeypatch):
    data, _ = trained
    page = open_page(monkeypatch, data / "model")
    assert not page.exception
    photo = data / "test" / "Aphid" / "2.png"
    page.file_uploader[0].upload(photo.name, photo.read_bytes(), "image/png").run()
    assert "Aphid" in page.success[0].value


def test_the_page_says_when_there_is_no_model(tmp_path, monkeypatch):
    import streamlit as st

    st.cache_resource.clear()
    page = open_page(monkeypatch, tmp_path)
    assert "Train one first" in page.error[0].value
