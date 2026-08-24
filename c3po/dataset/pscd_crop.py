import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F

from c3po.dataset.dataset import CDDataset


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


class PSCDCrop(CDDataset):
    """
    PSCD protocol:

      native panorama    : 4096x1152
      working panorama   : 1024x224
      horizontal crops   : 15 crops of 224x224
      crop stride/prefix : 57 / 1
      CSCDNet input      : 512x512
      train GT           : 512x512
      test GT            : 224x224
    """

    def __init__(
        self,
        root,
        train=True,
        input_size=512,
        randomflip=0.5,
    ):
        super(PSCDCrop, self).__init__(
            str(root),
            transforms=None,
        )

        self.root = Path(root)
        self.train = bool(train)

        self.name = "PSCD_Crop"
        self.num_classes = 2

        self.input_size_px = int(input_size)
        self.input_size = (
            self.input_size_px,
            self.input_size_px,
        )

        self.eval_size = (
            224,
            224,
        )

        if self.input_size_px != 512:
            raise ValueError(
                "PSCD_Crop requires --input-size 512, got {}".format(
                    self.input_size_px
                )
            )

        self.randomflip = (
            float(randomflip)
            if self.train
            else 0.0
        )

        self.crop_size = 224
        self.crop_num = 15
        self.crop_stride = 57
        self.crop_prefix = 1

        self.crop_positions = [
            self.crop_prefix
            + self.crop_stride * index
            for index in range(self.crop_num)
        ]

        folders = {
            name: self.root / name
            for name in ("t0", "t1", "mask")
        }

        for folder in folders.values():
            if not folder.is_dir():
                raise FileNotFoundError(
                    "Missing PSCD directory: {}".format(
                        folder
                    )
                )

        groups = {
            name: {
                path.name
                for path in folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            }
            for name, folder in folders.items()
        }

        if not (
            groups["t0"]
            == groups["t1"]
            == groups["mask"]
        ):
            raise RuntimeError(
                "PSCD t0/t1/mask filenames do not match: {}".format(
                    self.root
                )
            )

        self.names = sorted(groups["mask"])

        if not self.names:
            raise RuntimeError(
                "No PSCD panoramas found: {}".format(
                    self.root
                )
            )

        self.t0 = [
            str(folders["t0"] / name)
            for name in self.names
        ]

        self.t1 = [
            str(folders["t1"] / name)
            for name in self.names
        ]

        self.gt = [
            str(folders["mask"] / name)
            for name in self.names
        ]

        # Exact repeated-pixel weighting induced by the 15 crops.
        self.crop_coverage = np.zeros(
            1024,
            dtype=np.int64,
        )

        for x0 in self.crop_positions:
            self.crop_coverage[
                x0 : x0 + self.crop_size
            ] += 1

        mode = (
            "train"
            if self.train
            else "test"
        )

        print(
            "PSCD_Crop {}: {} panoramas, {} crops".format(
                mode,
                len(self.names),
                len(self),
            )
        )

        print(
            "  working panorama: 1024x224"
        )

        print(
            "  crop positions:",
            self.crop_positions,
        )

        print(
            "  model/eval size: 512x512 / 224x224"
        )

    def __len__(self):
        return (
            len(self.names)
            * self.crop_num
        )

    def _index(self, index):
        panorama_index, crop_index = divmod(
            int(index),
            self.crop_num,
        )

        return (
            panorama_index,
            crop_index,
            self.crop_positions[crop_index],
        )

    def get_raw(self, index):
        panorama_index, _, x0 = self._index(index)

        crop_box = (
            x0,
            0,
            x0 + self.crop_size,
            self.crop_size,
        )

        with Image.open(
            self.t0[panorama_index]
        ) as image:
            reference = (
                image.convert("RGB")
                .crop(crop_box)
            )

        with Image.open(
            self.t1[panorama_index]
        ) as image:
            query = (
                image.convert("RGB")
                .crop(crop_box)
            )

        with Image.open(
            self.gt[panorama_index]
        ) as image:
            mask = (
                image.convert("L")
                .crop(crop_box)
            )

        return [
            reference,
            query,
        ], mask

    def __getitem__(self, index):
        images, target = self.get_raw(index)

        if (
            self.train
            and random.random() < self.randomflip
        ):
            images = [
                F.hflip(image)
                for image in images
            ]

            target = F.hflip(target)

        images = [
            image.resize(
                self.input_size,
                RESAMPLE.BILINEAR,
            )
            for image in images
        ]

        if self.train:
            target = target.resize(
                self.input_size,
                RESAMPLE.NEAREST,
            )

        mean = (
            0.485,
            0.456,
            0.406,
        )

        std = (
            0.229,
            0.224,
            0.225,
        )

        image_tensor = torch.cat(
            [
                F.normalize(
                    F.to_tensor(image),
                    mean=mean,
                    std=std,
                )
                for image in images
            ],
            dim=0,
        )

        target_tensor = (
            F.to_tensor(target) != 0
        ).long()

        return image_tensor, target_tensor

    def get_mask_ratio(self):
        changed_pixels = 0
        total_pixels = 0

        coverage = self.crop_coverage[
            None,
            :
        ]

        for mask_path in self.gt:
            with Image.open(mask_path) as image:
                array = (
                    np.asarray(
                        image.convert("L"),
                        dtype=np.uint8,
                    )
                    > 0
                )

            if array.shape != (
                224,
                1024,
            ):
                raise RuntimeError(
                    "Unexpected working mask shape {}: {}".format(
                        array.shape,
                        mask_path,
                    )
                )

            changed_pixels += int(
                (
                    array.astype(np.int64)
                    * coverage
                ).sum()
            )

            total_pixels += int(
                self.crop_num
                * self.crop_size
                * self.crop_size
            )

        change_ratio = (
            changed_pixels
            / float(total_pixels)
        )

        static_ratio = (
            1.0 - change_ratio
        )

        # Existing C-3PO convention:
        # [change ratio, static ratio] becomes inverse-frequency
        # CE weights for [static, change].
        return [
            change_ratio,
            static_ratio,
        ]


def get_PSCD_Crop(
    args,
    train=True,
):
    split = (
        "train"
        if train
        else "test"
    )

    working_root_value = (
        getattr(args, "pscd_root", "")
        or os.environ.get("PSCD_WORK_ROOT", "")
    )

    if not working_root_value:
        raise ValueError(
            "--pscd-root or PSCD_WORK_ROOT is required for PSCD_Crop"
        )

    working_root = Path(working_root_value)

    return PSCDCrop(
        root=working_root / split,
        train=train,
        input_size=args.input_size,
        randomflip=args.randomflip,
    )
