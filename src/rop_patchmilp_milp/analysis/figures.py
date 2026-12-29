"""Visualise a local ROP350 mask archive over its source image."""

import argparse
from pathlib import Path

import numpy as np


def mask_overlay(archive, image, method, destination):
    from PIL import Image

    from ..early_rop_geometry import SIZE
    from ..early_rop_precompute import load_rgb

    with np.load(archive, allow_pickle=False) as arrays:
        if method not in arrays or method in {"field", "annotation"}:
            raise ValueError("Choose a localisation method from the report")
        lesion, prediction = (
            np.unpackbits(arrays[key], axis=-1, count=SIZE).astype(bool)
            for key in ("annotation", method)
        )
    rgb = load_rgb(image)
    result = (rgb * 0.65).astype(np.uint8)
    result[lesion & ~prediction] = (232, 77, 122)
    result[prediction & ~lesion] = (17, 196, 231)
    result[lesion & prediction] = (146, 255, 90)
    Image.fromarray(result).save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", default="current")
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    mask_overlay(args.archive, args.image, args.method, args.output)


if __name__ == "__main__":
    main()
