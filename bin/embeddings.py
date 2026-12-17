import argparse
import os
from pathlib import Path

import torch
from diffusers import FluxPipeline
from utils.prompt_cache import metadata, snapshot
from submodules.FlowEdit.idu_refine import default_src_prompt, default_tar_prompt

args = argparse.ArgumentParser()
args.add_argument("--dry-run", action="store_true")
dry = args.parse_args().dry_run
root = snapshot()
out = Path(os.environ["STATION_EMB_FILE"])
device = torch.device("cuda:0")
prompts = (default_src_prompt, default_tar_prompt)
meta = metadata(prompts, device)
for component in ("text_encoder", "text_encoder_2", "tokenizer", "tokenizer_2"):
    if not (Path(root) / component).is_dir():
        raise FileNotFoundError(component)
if not out.parent.is_dir() or out.exists():
    raise ValueError(out)
print(root, meta, out)
if not dry:
    pipe = FluxPipeline.from_pretrained(root, transformer=None, vae=None,
                                        torch_dtype=torch.float16, local_files_only=True)
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pairs = []
    with torch.no_grad():
        for i, prompt in enumerate(prompts):
            if i:
                pipe._guidance_scale = 5.5
            values = pipe.encode_prompt(prompt=prompt, prompt_2=None, device=device)
            if not all(t.dtype == torch.float16 and torch.isfinite(t).all() for t in values):
                raise ValueError("Invalid encoder output")
            pairs.append(tuple(t.cpu() for t in values))
    with out.open("xb") as f:
        torch.save(dict(meta=meta, pairs=pairs), f)
