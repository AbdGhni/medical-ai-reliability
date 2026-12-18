"""Export fp16 weights (small enough for GitHub) and a few test images for the demo.

Usage: python src/export.py --dataset pneumoniamnist
"""
import argparse
import pathlib

import numpy as np
import torch
import medmnist
from medmnist import INFO
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="pneumoniamnist")
ap.add_argument("--per_class", type=int, default=2)
a = ap.parse_args()
pathlib.Path("models").mkdir(exist_ok=True)
state = torch.load(f"results/{a.dataset}_resnet18.pt", map_location="cpu")
# fp16 weights, split into parts under 9 MB so they can be uploaded through
# GitHub's web interface; demo/app.py joins them back.
import io
buf = io.BytesIO()
torch.save({k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}, buf)
data = buf.getvalue()
for old in pathlib.Path("models").glob(f"{a.dataset}_resnet18_fp16.pt*"):
    old.unlink()
part = 9_000_000
for i in range(0, len(data), part):
    pathlib.Path(f"models/{a.dataset}_resnet18_fp16.pt.part{i // part}").write_bytes(data[i:i + part])

info = INFO[a.dataset]
ds = getattr(medmnist, info["python_class"])(split="test", download=True, size=64,
                                             root=str(pathlib.Path("~/.medmnist").expanduser()))
out = pathlib.Path("demo/examples") / a.dataset
out.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(0)
labels = np.array(ds.labels).ravel()
for c, name in info["label"].items():
    idx = rng.choice(np.where(labels == int(c))[0], a.per_class, replace=False)
    for i in idx:
        img = ds.imgs[i]
        Image.fromarray(img).save(out / f"{name.split(',')[0].replace(' ', '_')}_test{i}.png")
print("exported", a.dataset)
