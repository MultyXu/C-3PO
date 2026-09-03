import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F

from c3po.dataset.dataset import CDDataset


PAIRS = ((0, 1), (0, 2), (1, 2))


def list_ids(folder, scene):
    pattern = re.compile(
        r"^scene{}_(\d{{4}})\.jpg$".format(scene),
        re.IGNORECASE,
    )

    ids = []

    for path in folder.iterdir():
        if not path.is_file():
            continue

        match = pattern.match(path.name)

        if match is not None:
            ids.append(match.group(1))

    return sorted(ids, key=int)


def sample_fixed(ids, count):
    """Multy HSSDCD loader의 균등 fixed-count sampling."""
    ids = list(ids)

    if not ids or count <= 0:
        return []

    if len(ids) == 1:
        return [ids[0]] * count

    positions = (
        torch.linspace(
            0,
            len(ids) - 1,
            steps=count,
        )
        .round()
        .long()
        .tolist()
    )

    return [
        ids[
            max(
                0,
                min(len(ids) - 1, int(position)),
            )
        ]
        for position in positions
    ]


def frame_path(space, scene, frame_id):
    return (
        space
        / "scene{}_frames".format(scene)
        / "scene{}_{:04d}.jpg".format(
            scene,
            int(frame_id),
        )
    )


def mask_path(space, source, target, frame_id):
    stem = "change_mask_scene{}_to_scene{}".format(
        source,
        target,
    )

    return (
        space
        / "{}_frames".format(stem)
        / "{}_{:04d}.jpg".format(
            stem,
            int(frame_id),
        )
    )


def match_path(root, space, a, b):
    return (
        root
        / "scenes-cd-meta"
        / space
        / "view_match_default_{:02d}{:02d}.npz".format(
            min(a, b),
            max(a, b),
        )
    )


class HSSDStylePairCommon(CDDataset):
    """
    Pairwise TERDNet adapter for HSSD-CD-shaped datasets.

    Multy protocol:
      - canonical pairs: (0,1), (0,2), (1,2)
      - deterministic 48-frame query windows
      - 16 uniformly sampled query frames per window
      - combined top-1 view matching
      - exact same matched pair evaluated in both directions

    TERDNet protocol:
      - model input: 512x512 square stretch
      - train GT: 512x512
      - test GT / evaluation: 256x256
    """

    def __init__(
        self,
        roots,
        name,
        train=True,
        input_size=1024,
        eval_size=256,
        randomflip=0.5,
    ):
        super(HSSDStylePairCommon, self).__init__(
            root="",
            transforms=None,
        )

        self.roots = [
            (tag, Path(root))
            for tag, root in roots
        ]

        self.name = name
        self.num_classes = 2
        self.train = bool(train)
        self.split = "train" if train else "test"

        self.input_size_px = int(input_size)
        self.eval_size_px = int(eval_size)

        self.input_size = (
            self.input_size_px,
            self.input_size_px,
        )

        self.eval_size = (
            self.eval_size_px,
            self.eval_size_px,
        )

        self.randomflip = (
            float(randomflip)
            if train
            else 0.0
        )

        self.window_size = 48
        self.frames_per_window = 16

        self.windows = []
        self.variant_windows = {}
        self.variant_spaces = {}

        if self.input_size_px != 512:
            raise ValueError(
                "{} requires --input-size 512".format(
                    name
                )
            )

        self.scan()

        if not self.windows:
            raise RuntimeError(
                "No valid samples for {} {}".format(
                    name,
                    self.split,
                )
            )

        print(
            "{} {}: {} directed frames".format(
                self.name,
                self.split,
                len(self),
            )
        )

        print(
            "  windows: {} | window/sample: 48/16".format(
                len(self.windows)
            )
        )

        print(
            "  model/eval size: 512x512 / 256x256"
        )

        for tag in sorted(self.variant_windows):
            print(
                "  {}: {} spaces, {} windows, "
                "{} directed frames".format(
                    tag,
                    self.variant_spaces[tag],
                    self.variant_windows[tag],
                    self.variant_windows[tag]
                    * self.frames_per_window
                    * 2,
                )
            )

    def scan(self):
        for tag, root in self.roots:
            split_dir = root / self.split
            meta_dir = root / "scenes-cd-meta"

            if not split_dir.is_dir():
                raise FileNotFoundError(
                    "Split directory not found: {}".format(
                        split_dir
                    )
                )

            if not meta_dir.is_dir():
                raise FileNotFoundError(
                    "Metadata directory not found: {}".format(
                        meta_dir
                    )
                )

            spaces = sorted(
                [
                    path
                    for path in split_dir.iterdir()
                    if path.is_dir()
                ],
                key=lambda path: path.name,
            )

            self.variant_spaces[tag] = len(spaces)
            before = len(self.windows)

            for space in spaces:
                for a, b in PAIRS:
                    query_dir = (
                        space
                        / "scene{}_frames".format(b)
                    )

                    query_ids = list_ids(
                        query_dir,
                        b,
                    )

                    if not query_ids:
                        continue

                    npz_path = match_path(
                        root,
                        space.name,
                        a,
                        b,
                    )

                    if not npz_path.is_file():
                        raise FileNotFoundError(
                            "View-match file not found: {}".format(
                                npz_path
                            )
                        )

                    # i=min(a,b), j=max(a,b).
                    # Query side에 맞는 combined table을 선택한다.
                    key = (
                        "idx_i_to_j"
                        if b < a
                        else "idx_j_to_i"
                    )

                    with np.load(str(npz_path)) as data:
                        if key not in data:
                            raise KeyError(
                                "{} missing {}".format(
                                    npz_path,
                                    key,
                                )
                            )

                        table = np.asarray(data[key])

                    top1 = (
                        table
                        if table.ndim == 1
                        else table[:, 0]
                    )

                    valid_query_ids = []

                    for query_id in query_ids:
                        query_index = int(query_id)

                        if query_index >= len(top1):
                            raise IndexError(
                                "{} exceeds match table {}".format(
                                    query_id,
                                    npz_path,
                                )
                            )

                        if int(top1[query_index]) >= 0:
                            valid_query_ids.append(
                                query_id
                            )

                    for start in range(
                        0,
                        len(valid_query_ids),
                        self.window_size,
                    ):
                        window = valid_query_ids[
                            start : start + self.window_size
                        ]

                        selected_query_ids = sample_fixed(
                            window,
                            self.frames_per_window,
                        )

                        selected_reference_ids = [
                            "{:04d}".format(
                                int(top1[int(query_id)])
                            )
                            for query_id
                            in selected_query_ids
                        ]

                        self.windows.append(
                            (
                                tag,
                                str(space),
                                a,
                                b,
                                tuple(selected_reference_ids),
                                tuple(selected_query_ids),
                            )
                        )

            self.variant_windows[tag] = (
                len(self.windows) - before
            )

    def __len__(self):
        return (
            len(self.windows)
            * self.frames_per_window
            * 2
        )

    def paths(self, index):
        samples_per_window = (
            self.frames_per_window * 2
        )

        window_index, local_index = divmod(
            int(index),
            samples_per_window,
        )

        reverse = (
            local_index
            >= self.frames_per_window
        )

        frame_index = (
            local_index
            % self.frames_per_window
        )

        (
            _,
            space_text,
            a,
            b,
            reference_ids,
            query_ids,
        ) = self.windows[window_index]

        space = Path(space_text)
        reference_id = reference_ids[frame_index]
        query_id = query_ids[frame_index]

        if reverse:
            return (
                frame_path(space, b, query_id),
                frame_path(space, a, reference_id),
                mask_path(
                    space,
                    b,
                    a,
                    reference_id,
                ),
            )

        return (
            frame_path(space, a, reference_id),
            frame_path(space, b, query_id),
            mask_path(
                space,
                a,
                b,
                query_id,
            ),
        )

    def get_raw(self, index):
        reference_path, query_path, gt_path = (
            self.paths(index)
        )

        with Image.open(str(reference_path)) as image:
            reference = image.convert("RGB")

        with Image.open(str(query_path)) as image:
            query = image.convert("RGB")

        # JPEG ringing을 제거하기 위해 127로 threshold.
        with Image.open(str(gt_path)) as image:
            array = np.asarray(
                image.convert("L"),
                dtype=np.uint8,
            )

        mask = Image.fromarray(
            (
                (array > 127).astype(np.uint8)
                * 255
            ),
            mode="L",
        )

        return [reference, query], mask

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

        # HSSD/SceneSmith의 non-square image를
        # TERDNet 입력 크기로 square stretch.
        images = [
            image.resize(
                self.input_size,
                Image.BILINEAR,
            )
            for image in images
        ]

        target_size = (
            self.input_size
            if self.train
            else self.eval_size
        )

        target = target.resize(
            target_size,
            Image.NEAREST,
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
                    mean,
                    std,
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
        # Multy config의 pos_weight=5.0과 같은
        # static:change 상대 CE weight 1:5.
        return [
            1.0 / 6.0,
            5.0 / 6.0,
        ]


def get_HSSD_CD_Common(args, train=True):
    root = getattr(args, "hssd_root", "")
    if not root:
        raise ValueError(
            "--hssd-root is required for HSSD_CD_Common"
        )

    return HSSDStylePairCommon(
        [
            (
                "hssd",
                root,
            )
        ],
        "HSSD_CD_Common",
        train,
        args.input_size,
        256,
        args.randomflip,
    )


def get_SceneSmith_CD_Common(args, train=True):
    base = getattr(args, "scenesmith_root", "")
    if not base:
        raise ValueError(
            "--scenesmith-root is required for SceneSmith_CD_Common"
        )

    base = base.rstrip("/")

    return HSSDStylePairCommon(
        [
            (
                "house",
                base + "/SceneSmith_CD_House",
            ),
            (
                "room",
                base + "/SceneSmith_CD_Room",
            ),
        ],
        "SceneSmith_CD_Common",
        train,
        args.input_size,
        256,
        args.randomflip,
    )
