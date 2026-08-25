import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

# PSCD/CroppedPSCD are copied directly from RobustSCD.
from .rscd_pscd import CroppedPSCD


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class PSCDCrop(Dataset):
    """
    C-3PO adapter around RobustSCD's CroppedPSCD.

    Dataset protocol is entirely defined by RobustSCD:
      - pscd.train.index: 616 panoramas
      - pscd.val.index:    77 panoramas
      - pscd.test.index:   77 panoramas
      - 15 horizontal 224x224 crops
      - input pair: t0, t1
      - target: mask_t0

    This class only converts RobustSCD samples to C-3PO's model format.
    """

    def __init__(
        self,
        root,
        mode="train",
        input_size=512,
        train=False,
        randomflip=0.0,
    ):
        self.root = root
        self.mode = mode
        self.input_size = int(input_size)
        self.train = bool(train)
        self.randomflip = float(randomflip)

        self.dataset = CroppedPSCD(
            root,
            mode=mode,
            crop_num=15,
            use_mask_t0=True,
            use_mask_t1=False,
        )

        self.name = "PSCD_Crop"
        self.num_classes = 2

    def __len__(self):
        return len(self.dataset)

    @staticmethod
    def _normalize(image):
        mean = image.new_tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = image.new_tensor(IMAGENET_STD).view(3, 1, 1)
        return (image - mean) / std

    def __getitem__(self, index):
        # Exactly the crop and GT selected by RobustSCD.
        t0, t1, mask_t0 = self.dataset[index]

        t0 = torch.from_numpy(
            np.ascontiguousarray(t0)
        ).permute(2, 0, 1).float()

        t1 = torch.from_numpy(
            np.ascontiguousarray(t1)
        ).permute(2, 0, 1).float()

        mask = torch.from_numpy(
            np.ascontiguousarray(mask_t0)
        ).unsqueeze(0).float()

        # C-3PO augmentation only; applied consistently.
        if self.train and random.random() < self.randomflip:
            t0 = torch.flip(t0, dims=(-1,))
            t1 = torch.flip(t1, dims=(-1,))
            mask = torch.flip(mask, dims=(-1,))

        # Model input resolution.
        t0 = F.interpolate(
            t0.unsqueeze(0),
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        t1 = F.interpolate(
            t1.unsqueeze(0),
            size=(self.input_size, self.input_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        t0 = self._normalize(t0)
        t1 = self._normalize(t1)

        # Training target follows model input resolution.
        # Validation/test target remains at PSCD native crop resolution 224x224.
        if self.train:
            mask = F.interpolate(
                mask.unsqueeze(0),
                size=(self.input_size, self.input_size),
                mode="nearest",
            ).squeeze(0)

        mask = (mask > 0).long()

        image = torch.cat([t0, t1], dim=0)

        return image, mask

    def get_mask_ratio(self):
        change_pixels = 0
        total_pixels = 0

        # Count exactly the same cropped training pixels used by CroppedPSCD.
        for filename in self.dataset._filenames:
            path = os.path.join(
                self.dataset._mask_t0,
                filename,
            )

            mask = np.asarray(Image.open(path)) > 0

            mask = mask[
                :,
                self.dataset.cropped_prefix:
                self.dataset.cropped_prefix
                + self.dataset.cropped_length,
            ]

            for crop_idx in range(self.dataset.crop_num):
                start = self.dataset.stride * crop_idx
                crop = mask[:, start:start + 224]

                change_pixels += int(crop.sum())
                total_pixels += int(crop.size)

        change_ratio = change_pixels / float(total_pixels)
        background_ratio = 1.0 - change_ratio

        # Same convention as C-3PO's CDDataset.
        return [change_ratio, background_ratio]

    def get_pil(self, image, mask, pred=None):
        image = image.detach().cpu().float()

        mean = torch.tensor(
            IMAGENET_MEAN,
            dtype=image.dtype,
        ).view(3, 1, 1)

        std = torch.tensor(
            IMAGENET_STD,
            dtype=image.dtype,
        ).view(3, 1, 1)

        t0 = (image[:3] * std + mean).clamp(0, 1)
        t1 = (image[3:6] * std + mean).clamp(0, 1)

        def rgb_to_pil(tensor):
            array = (
                tensor.permute(1, 2, 0).numpy()
                * 255.0
            ).round().clip(0, 255).astype(np.uint8)

            return Image.fromarray(array, mode="RGB")

        def mask_to_pil(tensor, size):
            array = tensor.detach().cpu().squeeze().numpy()
            array = ((array > 0).astype(np.uint8) * 255)

            output = Image.fromarray(array, mode="L")

            resampling = (
                Image.Resampling.NEAREST
                if hasattr(Image, "Resampling")
                else Image.NEAREST
            )

            return output.resize(size, resampling).convert("RGB")

        t0 = rgb_to_pil(t0)
        t1 = rgb_to_pil(t1)

        width, height = t0.size

        output = Image.new(
            "RGB",
            (width * 2, height * 2),
        )

        output.paste(t0, (0, 0))
        output.paste(t1, (width, 0))
        output.paste(
            mask_to_pil(mask, (width, height)),
            (0, height),
        )

        if pred is not None:
            output.paste(
                mask_to_pil(pred, (width, height)),
                (width, height),
            )

        return output


def get_PSCD_Crop(args, train=True):
    root = (
        getattr(args, "pscd_root", None)
        or os.environ.get("PSCD_WORK_ROOT")
    )

    if not root:
        raise ValueError(
            "--pscd-root or PSCD_WORK_ROOT is required for PSCD_Crop"
        )

    # Normal training:
    #   train loader -> RSCD train
    #   evaluation loader -> RSCD val
    #
    # --test-only:
    #   evaluation loader -> RSCD test
    if train:
        mode = "train"
    elif getattr(args, "test_only", False):
        mode = "test"
    else:
        mode = "val"

    dataset = PSCDCrop(
        root=root,
        mode=mode,
        input_size=args.input_size,
        train=train,
        randomflip=args.randomflip,
    )

    print(
        "PSCD_Crop {}: {} panoramas, {} crops".format(
            mode,
            len(dataset.dataset._filenames),
            len(dataset),
        )
    )

    return dataset
