"""Trains the network and shows how good it is on photos that it never saw.

    python train.py --data Jute_Pest_Dataset
"""

import argparse
from pathlib import Path

import numpy as np

import pests


def report(labels, answers, names) -> str:
    """How many photos of each pest were named correctly, the worst first."""
    lines = []
    for i, name in enumerate(names):
        mine = labels == i
        if mine.any():
            lines.append(((answers[mine] == i).mean(), f"{(answers[mine] == i).sum():4} of {mine.sum():3}  {name}"))
    biggest = np.bincount(labels).max() / len(labels)
    return "\n".join([
        *(line for _, line in sorted(lines)),
        "",
        f"Correct: {(answers == labels).mean():.1%} of {len(labels)} test photos",
        f"Always naming the most common pest would give {biggest:.1%}",
    ])


def train(data, folder, epochs=30, patience=5) -> str:
    from tensorflow import keras

    data = Path(data)
    for part in ("train", "val", "test"):
        if not (data / part).is_dir():
            raise FileNotFoundError(f"The folder {data / part} is missing. See README.md for the photos.")
    images, labels, names = pests.read_folder(data / "train")
    val_images, val_labels, _ = pests.read_folder(data / "val", names)
    test_images, test_labels, _ = pests.read_folder(data / "test", names)
    print(f"{len(images)} photos of {len(names)} pests to learn from")

    keras.utils.set_random_seed(42)
    model = pests.build(len(names))
    # A pest with few photos counts as much as one with many
    counts = np.bincount(labels, minlength=len(names))
    weights = {i: len(labels) / (len(names) * count) for i, count in enumerate(counts) if count}
    # Stop when the validation photos no longer get better, and go back to the best moment
    stop = keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)
    model.fit(images, labels, validation_data=(val_images, val_labels), epochs=epochs,
              class_weight=weights, callbacks=[stop], verbose=2)

    pests.save(model, names, folder)
    return report(test_labels, model.predict(test_images, verbose=0).argmax(axis=1), names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="Jute_Pest_Dataset", help="folder with train, val and test")
    parser.add_argument("--model", default="model", help="where to save the model")
    parser.add_argument("--epochs", type=int, default=30, help="most rounds through all photos")
    args = parser.parse_args()
    try:
        print("\n" + train(args.data, args.model, args.epochs))
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
