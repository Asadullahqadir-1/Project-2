"""Names the pest on one or more photos.

    python predict.py leaf.jpg
"""

import argparse

import pests


def main(args=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photos", nargs="+")
    parser.add_argument("--model", default="model", help="folder with the trained model")
    args = parser.parse_args(args)
    try:
        model, names = pests.load(args.model)
    except FileNotFoundError as error:
        print(error)
        return 1

    problems = 0
    for photo in args.photos:
        try:
            answers = pests.guess(model, names, photo)
        except OSError as error:
            print(f"{photo}: cannot be opened ({error})")
            problems += 1
            continue
        print(f"{photo}: " + ", ".join(f"{name} {chance:.0%}" for name, chance in answers))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
