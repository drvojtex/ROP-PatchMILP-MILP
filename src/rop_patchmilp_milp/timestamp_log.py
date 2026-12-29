"""Timestamp nonempty stdout lines while preserving visual blank lines."""

import logging
import sys


def main():
    logger = logging.getLogger("retina.classification")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S%z")
    )
    logger.addHandler(handler)
    for line in sys.stdin:
        if line.strip():
            logger.info(line.rstrip("\n"))
        else:
            print(flush=True)


if __name__ == "__main__":
    main()
