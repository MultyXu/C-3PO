# %%
import torch

ckpt = torch.load("/home/multyxu/Projects/vggt-omega/cd_baselines/C-3PO/checkpoints/resnet18_iade_4_deeplabv3_ChangeSim_Binary.pth", map_location="cpu", weights_only=False)
# %%
import c3po
# %%
import c3po