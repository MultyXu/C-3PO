import types
from collections import OrderedDict

import torch
import torch.nn as nn

from c3po.model.TANet import dr_tanet_refine_resnet18, dr_tanet_resnet18, tanet_refine_resnet18, tanet_resnet18
try:
    from c3po.model.cscdnet import cdresnet, cscdnet
except ImportError:
    print("Warning: cscdnet import failed.  If you need it, install the requirements in c3po/model/cscdnet/requirements.txt")
    
from c3po.model.unet import FC_EF
from c3po.model.siamunet_conc import FC_Siam_conc
from c3po.model.siamunet_diff import FC_Siam_diff
from c3po.model.changenet import changenet


from c3po.model.FCN import resnet18_mtf_msf_fcn, biresnet18_mtf_msf_fcn, resnet18_msf_fcn

from c3po.model.DeepLabV3 import resnet18_mtf_msf_deeplabv3, mtf_resnet18_msf_deeplabv3, resnet18_msf_mtf_deeplabv3, resnet18_msf_deeplabv3_mtf
from c3po.model.DeepLabV3 import mobilenetv2_mtf_msf_deeplabv3
from c3po.model.DeepLabV3 import vgg16bn_mtf_msf_deeplabv3
from c3po.model.DeepLabV3 import resnet50_mtf_msf_deeplabv3
from c3po.model.DeepLabV3 import swinT_mtf_msf_deeplabv3
from c3po.model.DeepLabV3 import resnet18_msf_deeplabv3


model_dict = {
    'dr_tanet_refine_resnet18': dr_tanet_refine_resnet18,
    'dr_tanet_resnet18': dr_tanet_resnet18,
    'tanet_refine_resnet18': tanet_refine_resnet18,
    'tanet_resnet18': tanet_resnet18,

    'fc_ef': FC_EF,
    'fc_siam_conc': FC_Siam_conc,
    'fc_siam_diff': FC_Siam_diff,

    'changenet': changenet,

    'cdresnet': cdresnet if 'cdresnet' in locals() else None,
    'cscdnet': cscdnet if 'cscdnet' in locals() else None,

    'resnet18_mtf_msf_fcn': resnet18_mtf_msf_fcn,
    'biresnet18_mtf_msf_fcn': biresnet18_mtf_msf_fcn,
    'resnet18_msf_fcn': resnet18_msf_fcn,

    'resnet18_msf_deeplabv3': resnet18_msf_deeplabv3,
    'resnet18_mtf_msf_deeplabv3': resnet18_mtf_msf_deeplabv3,
    'mtf_resnet18_msf_deeplabv3': mtf_resnet18_msf_deeplabv3,
    'resnet18_msf_mtf_deeplabv3': resnet18_msf_mtf_deeplabv3,
    'resnet18_msf_deeplabv3_mtf': resnet18_msf_deeplabv3_mtf,

    'mobilenetv2_mtf_msf_deeplabv3': mobilenetv2_mtf_msf_deeplabv3,
    'vgg16bn_mtf_msf_deeplabv3': vgg16bn_mtf_msf_deeplabv3,
    'resnet50_mtf_msf_deeplabv3': resnet50_mtf_msf_deeplabv3,
    'swinT_mtf_msf_deeplabv3': swinT_mtf_msf_deeplabv3,

}


class C3POModelWrapper(nn.Module):
    """Wrap a C-3PO model for use in the VGGT-Omega evaluation pipeline.

    Input contract (VGGT format):
        images  (B, 2, 3, H, W)  float32 in [0, 1]

    Output contract:
        {"change_prob": (B, 2, H, W)}  float32 in {0, 1}
        — prediction in slot 0 when t0_target=True (default),
          zeros in the other slot.

    C-3PO internally expects a single (B, 6, H, W) tensor whose channels are
    the two ImageNet-normalised frames concatenated along the channel dim.
    Its backbone does `torch.split(img, 3, 1)` to recover t0/t1.  The model
    outputs an OrderedDict{"out": (B, num_classes, H, W)} logits; we take
    argmax over dim=1 to obtain the binary prediction.
    """

    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __init__(
        self,
        model: nn.Module,
        t0_target: bool = True,
        mean=_IMAGENET_MEAN,
        std=_IMAGENET_STD,
    ):
        super().__init__()
        self.model = model
        self.t0_target = t0_target

        # Register as buffers so .to(device) moves them automatically.
        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t  = torch.tensor(std,  dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean_t)
        self.register_buffer("std",  std_t)

    def forward(self, images: torch.Tensor):
        """images: (B, 2, 3, H, W) float32 in [0, 1]."""
        assert images.shape[1] == 2, (
            f"C3POModelWrapper expects 2 frames, got {images.shape[1]}"
        )

        # Normalise each frame with ImageNet stats.
        t0 = (images[:, 0] - self.mean) / self.std  # (B, 3, H, W)
        t1 = (images[:, 1] - self.mean) / self.std  # (B, 3, H, W)

        # Concat on channel dim — matches the dataset's ConcatImages transform
        # and the backbone's torch.split(img, 3, 1) call.
        x = torch.cat([t0, t1], dim=1)  # (B, 6, H, W)

        out = self.model(x)
        if isinstance(out, OrderedDict):
            out = out["out"]
        # out: (B, num_classes, H, W) logits

        pred = out.argmax(dim=1).float()  # (B, H, W)  binary {0, 1}

        # Build (B, 2, H, W) with prediction in the labeled slot, zeros elsewhere.
        zeros = torch.zeros_like(pred)
        if self.t0_target:
            change_prob = torch.stack([pred, zeros], dim=1)
        else:
            change_prob = torch.stack([zeros, pred], dim=1)

        return {"change_prob": change_prob}

    def save_ckpt(self, path: str):
        torch.save(self.model.state_dict(), path)


def get_C3PO_model_for_vggt(
    ckpt: str,
    model_name: str,
    mtf: str,
    msf: int,
    num_classes: int = 2,
    t0_target: bool = True,
    device: str = "cpu",
    **kwargs,
) -> C3POModelWrapper:
    """Build and load a C-3PO model wrapped for VGGT-Omega evaluation.

    Args:
        ckpt:        Path to the C-3PO checkpoint (.pth).
        model_name:  Key into ``model_dict`` (e.g. ``"resnet18_mtf_msf_deeplabv3"``).
        mtf:         Temporal-merge mode string passed to the backbone (e.g. ``"iade"``).
        msf:         Number of MSF FPN scales (e.g. ``4``).
        num_classes: Number of output classes (default 2 for binary CD).
        t0_target:   If True (default), write the prediction into frame-slot 0 and
                     zeros into slot 1.  Set False to swap.
        device:      Torch device string (e.g. ``"cpu"``, ``"cuda"``).

    Returns:
        A frozen, eval-mode ``C3POModelWrapper``.
    """
    # Build a minimal args namespace — the only attributes the factory functions
    # read are .model, .mtf, .msf, .num_classes.
    args = types.SimpleNamespace(
        model=model_name,
        mtf=mtf,
        msf=msf,
        num_classes=num_classes,
    )

    model = model_dict[model_name](args)

    print(f"Loading C-3PO checkpoint: {ckpt}")
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = checkpoint["model"]
    ret = model.load_state_dict(sd, strict=False)
    print(f"C-3PO load result: {ret}")

    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return C3POModelWrapper(model, t0_target=t0_target)
