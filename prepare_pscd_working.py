#!/usr/bin/env python3

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image


RESAMPLE = (
    Image.Resampling
    if hasattr(Image, "Resampling")
    else Image
)

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
}


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="Original PSCD root containing train/ and test/",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Output root for the preprocessed 1024x224 PSCD data",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=8,
    )

    return parser.parse_args()


def valid_files(folder):
    return {
        path.name
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    }


def process_file(source, destination, mode):
    if destination.is_file() and destination.stat().st_size > 0:
        return "cached", destination

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with Image.open(source) as image:
        image = image.convert(mode)

        interpolation = (
            RESAMPLE.NEAREST
            if mode == "L"
            else RESAMPLE.BICUBIC
        )

        image = image.resize(
            (1024, 224),
            interpolation,
        )

        temporary = destination.with_name(
            destination.stem
            + ".tmp"
            + destination.suffix
        )

        image.save(temporary)
        os.replace(temporary, destination)

    return "created", destination


def main():
    args = parse_args()

    tasks = []

    expected_counts = {
        "train": 616,
        "test": 154,
    }

    for split in ("train", "test"):
        split_root = args.source_root / split

        groups = {
            name: valid_files(split_root / name)
            for name in ("t0", "t1", "mask")
        }

        if not (
            groups["t0"]
            == groups["t1"]
            == groups["mask"]
        ):
            raise RuntimeError(
                "{} t0/t1/mask filenames do not match.".format(
                    split
                )
            )

        names = sorted(groups["mask"])

        print(
            "{} panoramas: {}".format(
                split,
                len(names),
            )
        )

        if len(names) != expected_counts[split]:
            raise RuntimeError(
                "Expected {} {} panoramas, found {}.".format(
                    expected_counts[split],
                    split,
                    len(names),
                )
            )

        for name in names:
            for subdir, mode in (
                ("t0", "RGB"),
                ("t1", "RGB"),
                ("mask", "L"),
            ):
                tasks.append(
                    (
                        split_root / subdir / name,
                        args.output_root / split / subdir / name,
                        mode,
                    )
                )

    created = 0
    cached = 0

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:
        futures = [
            executor.submit(
                process_file,
                source,
                destination,
                mode,
            )
            for source, destination, mode in tasks
        ]

        for index, future in enumerate(
            as_completed(futures),
            start=1,
        ):
            status, _ = future.result()

            if status == "created":
                created += 1
            else:
                cached += 1

            if index % 100 == 0 or index == len(futures):
                print(
                    "{}/{} | created={} cached={}".format(
                        index,
                        len(futures),
                        created,
                        cached,
                    )
                )

    print("Output root:", args.output_root)
    print("PSCD working panorama preparation: PASS")


if __name__ == "__main__":
    main()
