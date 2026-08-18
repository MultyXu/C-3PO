# %%
from c3po.dataset.changesim import get_ChangeSim_Binary
from dataclasses import dataclass

@dataclass
class Args:
    intpu_size = 256

dataset = get_ChangeSim_Binary(Args(), train=False)
# %%
