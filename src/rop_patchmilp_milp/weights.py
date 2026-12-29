"""Fetch and verify the torchvision MobileNetV3-Small ImageNet initialisation."""

import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from .early_rop_model import MOBILE_SHA256, MOBILE_WEIGHTS

URL = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"


def verify(path: Path) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MOBILE_SHA256:
            raise ValueError(f"ImageNet weight hash mismatch: {path}")


def main() -> None:
    if not MOBILE_WEIGHTS.is_file():
        MOBILE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=MOBILE_WEIGHTS.parent) as tmp:
            candidate = Path(tmp) / "weights.pth"
            with urlopen(URL, timeout=60) as response, candidate.open("wb") as target:
                copyfileobj(response, target)
            verify(candidate)
            candidate.replace(MOBILE_WEIGHTS)
    verify(MOBILE_WEIGHTS)
    print(f"Verified {MOBILE_WEIGHTS}")


if __name__ == "__main__":
    main()
