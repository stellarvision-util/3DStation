import hashlib
import os
from pathlib import Path

import diffusers
import torch

REV = "45d95c497444bbaebe766e1528792fc9158c0c3a"


def snapshot():
    root = Path(os.environ["STATION_SNAPSHOT"]).resolve(strict=True)
    if root.name != REV:
        raise ValueError("FLUX snapshot mismatch")
    return str(root)


def metadata(prompts, device):
    return dict(snapshot=REV, dtype="torch.float16", device=str(device),
                torch=str(torch.__version__), diffusers=diffusers.__version__,
                prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],
                max_sequence_length=512)


def load_cache(prompts, device):
    data = torch.load(os.environ["STATION_EMB_FILE"], weights_only=True, map_location="cpu")
    if data["meta"] != metadata(prompts, device):
        raise ValueError("Incompatible FLUX prompt cache")
    pairs = data["pairs"]
    if len(pairs) != 2 or any(len(group) != 3 for group in pairs):
        raise ValueError("Incomplete cache")
    for group in pairs:
        for t in group:
            if t.dtype != torch.float16 or not torch.isfinite(t).all():
                raise ValueError("Prompt dtype or finite check failed")
    return tuple(tuple(t.to(device) for t in group) for group in pairs)
