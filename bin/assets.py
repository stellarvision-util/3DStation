"""Fetch and verify pinned files. Run from an environment initialized with env.sh."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

root = Path(os.environ["K"])
hub = Path(os.environ["HF_HOME"]) / "hub"
locks = json.loads((root / "locks/models.json").read_text())
scenes = ["JAX_" + n for n in ("068", "214", "004", "260")]
origins = ["[30.34880, -81.66375, -40.0]", "[30.31646, -81.66353, -40.0]",
           "[30.35782, -81.70643, -40.0]", "[30.31184, -81.66350, -40.0]"]

def verify(path, size, digest):
    if path.stat().st_size != size:
        raise ValueError(f"Size mismatch: {path}")
    h = hashlib.sha256()
    if len(digest) == 40:
        h = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    if h.hexdigest() != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return path

def snapshot(repo, rev, rows, fetch, kind="model", local=None):
    cache = hub / ("models--" + repo.replace("/", "--"))
    folder = local or cache / "snapshots" / rev
    if fetch:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, revision=rev, repo_type=kind, cache_dir=hub,
                          local_dir=local, allow_patterns=[r[0] for r in rows],
                          token=os.environ.get("HF_TOKEN") if repo.startswith("black-forest") else False)
    for name, size, digest in rows:
        verify(folder / name, size, digest)
    if fetch and not local:
        refs = cache / "refs"
        refs.mkdir(exist_ok=True)
        (refs/"main").write_text(rev)
    if not local and (cache/"refs/main").read_text().strip() != rev:
        raise ValueError(f"Offline revision mismatch: {repo}")
    print(repo, rev, len(rows), "verified", flush=True)

def single(url, target, digest, fetch):
    if fetch and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
            with urllib.request.urlopen(url, timeout=120) as src:
                shutil.copyfileobj(src, tmp)
            tmp.flush()
            verify(Path(tmp.name), os.fstat(tmp.fileno()).st_size, digest)
            os.link(tmp.name, target)
    verify(target, target.stat().st_size, digest)
    print(target.name, "verified")

def weights(group, fetch):
    if group in ("models", "training"):
        for name in ("black-forest-labs/FLUX.1-dev", "Ruicheng/moge-vitl"):
            item = locks[name]
            snapshot(name, item["revision"], item["files"], fetch)
    if group in ("models", "image", "image-hub"):
        name = "openai/clip-vit-large-patch14-336"
        item = locks[name]
        snapshot(name, item["revision"], item["files"], fetch)
        torch_cache = Path(os.environ["TORCH_HOME"]) / "hub"
        single("https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
               torch_cache/"checkpoints/alexnet-owt-7be5be79.pth",
               "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02", fetch)
        lp = "LPIPS_v0.1_alex-df73285e.pth"
        single("https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/"+lp,
               torch_cache/"pyiqa"/lp, "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0", fetch)
    if group in ("models", "image"):
        digest = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        single(f"https://openaipublic.azureedge.net/clip/models/{digest}/ViT-B-32.pt",
               Path.home()/".cache/clip/ViT-B-32.pt", digest, fetch)

def datasets(fetch):
    for name, rev, prefix in [
        ("Skyfall-GS-datasets", "82bcd8ae044afcf3182d335a47d0694ba2b4daa2", "datasets_JAX"),
        ("Skyfall-GS-eval", "8bed6a833bf8e95fd99c8ad15622517a0bc68348", "data_eval_JAX")]:
        repo = "jayinnn/"+name
        rows = json.loads((root/"locks"/(name+".json")).read_text())
        snapshot(repo, rev, rows, fetch, "dataset", root/"data/downloads"/name)
    ply = "jayinnn/Skyfall-GS-ply"
    snapshot(ply, locks[ply]["revision"], locks[ply]["files"], fetch, local=root/"data/ply")
    if fetch:
        data = root/"data"
        evaluation = data/"data_eval_JAX"
        if not evaluation.exists():
            evaluation.symlink_to(data/"downloads/Skyfall-GS-eval/data_eval_JAX", target_is_directory=True)
        for scene, origin in zip(scenes, origins):
            src = data/"downloads/Skyfall-GS-datasets/datasets_JAX"/scene
            dest = data/"datasets_JAX"/scene
            for base in (dest, dest/"outputs_skew"):
                base.mkdir(parents=True, exist_ok=True)
                for name in ("cameras","images","masks"):
                    if not (base/name).exists():
                        (base/name).symlink_to(src/name, target_is_directory=True)
                for name in ("transforms_test.json","transforms_train.json","points3D.ply","points3D.txt"):
                    if not (base/name).exists():
                        shutil.copyfile(src/name, base/name)
            enu = dest/"outputs_srtm/enu_observer_latlonalt.json"
            enu.parent.mkdir(exist_ok=True)
            enu.write_text(origin+"\n")

    subprocess.run(["sha256sum", "--quiet", "-c", root/"locks/origins.sha256"], cwd=root, check=True)

def truth(fetch):
    target = root/"data/gt/DFC2019/Track3-Truth"
    manifest = root/"locks/truth.sha256"
    rows = [line.split() for line in manifest.read_text().splitlines()]
    if fetch and not all((target/name).is_file() for _,name in rows):
        url = os.environ["DFC_TRUTH_URL"]
        if not url.startswith("https://"):
            raise ValueError("Expected HTTPS URL of Track 3 truth ZIP")
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root/"runtime/tmp") as tmp:
            archive = Path(tmp)/"truth.zip"
            urllib.request.urlretrieve(url, archive)
            with zipfile.ZipFile(archive) as z:
                for digest, name in rows:
                    member, = [p for p in z.namelist() if Path(p).name == name]
                    part = Path(tmp)/name
                    with z.open(member) as src, part.open("wb") as dst:
                        shutil.copyfileobj(src,dst)
                    verify(part,part.stat().st_size,digest)
                    part.replace(target/name)
    subprocess.run(["sha256sum","-c",manifest], cwd=target, check=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["fetch","check"])
    p.add_argument("group", choices=["models","image","image-hub","training","data","truth"])
    args = p.parse_args()
    fetch = args.action == "fetch"
    if fetch:
        os.environ.update(HF_HUB_OFFLINE="0", HF_HUB_DISABLE_XET="1")
    if args.group == "data":
        datasets(fetch)
    elif args.group == "truth":
        truth(fetch)
    else:
        weights(args.group, fetch)
