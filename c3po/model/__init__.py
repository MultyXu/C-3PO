import torch

from c3po.model.TANet import dr_tanet_refine_resnet18, dr_tanet_resnet18, tanet_refine_resnet18, tanet_resnet18
# from model.cscdnet import cdresnet, cscdnet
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

    # 'cdresnet': cdresnet,
    # 'cscdnet': cscdnet,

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

class C3POModelWrapper(torch.nn.Module):
    def __init__(self, model, **kwargs):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        """Recive a VGGT dataset like input"""
        # TODO(multy): figure out image order
        assert images.shape[1] == 2, "Expected 2 images in the input tensor"
        input_1 = images[:, 0]  # (B, C, H, W)
        input_2 = images[:, 1]  # (B, C, H, W)
        predict = self.model(input_1, input_2)  # (B, H, W, 2) for binary
        predict = torch.argmax(predict, dim=-1)  # (B, H, W) [0, 1]
        # convert to VGGT model format, by stacking zeros to the other image frame
        # requires (B, N, H, W)
        if self.t0_target:
            # Stack zeros to the second image frame
            predict = torch.stack([predict, torch.zeros_like(predict)], dim=1)
        else:
            # Stack zeros to the first image frame
            predict = torch.stack([torch.zeros_like(predict), predict], dim=1)
        predict = {"change_prob": predict}
        return predict

def get_C3PO_model_for_vggt(model_name, args, ckpt=None, test_only=True, **kwargs):
    model = model_dict[model_name](args)
    print("load from: {}".format(ckpt))
    checkpoint = torch.load(ckpt, map_location='cpu')
    sd = checkpoint['model']
    ret = model.load_state_dict(sd, strict=not test_only)
    print("load ret: {}".format(ret))
    return C3POModelWrapper(model, **kwargs)