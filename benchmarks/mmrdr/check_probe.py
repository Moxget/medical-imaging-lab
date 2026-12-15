"""Reject incomplete visual backbones before the author's non-strict load."""
from pathlib import Path
import sys

import torch
from torchvision.models import resnet50


def check(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    reference = resnet50(weights=None)
    reference.fc = torch.nn.Identity()
    prefix = "vision_model.model."
    visual = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    reference.load_state_dict(visual, strict=True)
    if not all(torch.isfinite(x).all() for x in visual.values()):
        raise ValueError("Non-finite encoder weights")
    print(path.name, "validated", len(visual), "visual tensors")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
