"""Optional IDU memory instrumentation and reversible device placement."""
import hashlib
import json
import os
import time
from contextlib import contextmanager

import torch


class Peaks:
    def __init__(self):
        self.path = os.getenv("STATION_MEMLOG")
        self.stage = None
        self.started = False

    def emit(self, **row):
        if self.path:
            with open(self.path, "a", encoding="utf8") as out:
                print(json.dumps(row), file=out)

    def cleanup(self):
        if not self.path:
            torch.cuda.empty_cache()
            return
        before = torch.cuda.memory_reserved()
        torch.cuda.empty_cache()
        self.emit(event="empty_cache", before=before, after=torch.cuda.memory_reserved())

    def switch(self, stage=None):
        if not self.path:
            return
        if not self.started:
            import subprocess
            free = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                            "--format=csv,noheader,nounits"], text=True)
            self.emit(event="start", gpu_free_MiB=free.strip())
            self.started = True
        torch.cuda.synchronize()
        if self.stage is not None:
            row = dict(**host_stats(), stage=self.stage, elapsed_s=time.perf_counter() - self.start,
                       max_memory_allocated=torch.cuda.max_memory_allocated(),
                       max_memory_reserved=torch.cuda.max_memory_reserved())
            with open(self.path, "a", encoding="utf8") as out:
                print(json.dumps(row), file=out)
        torch.cuda.reset_peak_memory_stats()
        self.stage = stage
        self.start = time.perf_counter()


def _digest(items):
    h = hashlib.sha256()
    for x, device in items:
        h.update(str((x.dtype, x.shape, x.device)).encode())
        h.update(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return h.hexdigest()


_checked = False


@contextmanager
def park(enabled, moge):
    global _checked
    if not enabled:
        yield
        return
    # Render-only objects under no_grad. Preserve Parameter identity, including
    # aliases shared with the checkpoint and optimizer. No live backward graph.
    unique = {id(x): x for x in [*moge.model.parameters(), *moge.model.buffers()] if x.is_cuda}
    items = [(x, x.device) for x in unique.values()]
    if not _checked:
        before = _digest(items)
    try:
        for x, _ in items:
            x.data = x.detach().cpu()
        torch.cuda.empty_cache()
        yield
    finally:
        for x, device in items:
            if x.device != device:
                x.data = x.detach().to(device)
        if not _checked:
            after = _digest(items)
            print("Gaussian state roundtrip SHA256", before, after, "tensors", len(items))
            if not items or before != after:
                raise RuntimeError("IDU device roundtrip mismatch")
            _checked = True

def host_stats():
    import resource
    def kib(path, key):
        with open(path) as f:
            return int(next(line for line in f if line.startswith(key)).split()[1])
    return dict(VmRSS_kib=kib("/proc/self/status", "VmRSS:"),
                ru_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                MemAvailable_kib=kib("/proc/meminfo", "MemAvailable:"))


def rng_hashes():
    import random
    import numpy as np
    import pickle
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state().numpy(),
              torch.cuda.get_rng_state().cpu().numpy())
    return {key: hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()
            for key, value in zip(("python", "numpy", "cpu", "cuda"), states)}


def stop_record(root, folder, depths, choices):
    from pathlib import Path
    import numpy as np
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    files = sorted(Path(folder).glob("*.png"))
    if not len(files) == len(depths) == len(choices) == 108:
        raise RuntimeError("Expected 108 PNGs, depth maps and n_max samples")
    record = dict(png={p.name: sha(p.read_bytes()) for p in files},
                  depth=[sha(np.ascontiguousarray(d).tobytes()) for d in depths],
                  n_max=choices, rng=rng_hashes())
    with open(Path(root) / "idu_stop.jsonl", "x") as out:
        print(json.dumps(record), file=out)
