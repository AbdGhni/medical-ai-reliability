"""Gradio demo: pick a test image (or upload one), see the raw and calibrated
probabilities and the 90% conformal prediction set.

Run from the repository root (after training, or with the weights in models/):
    python demo/app.py
"""
import io
import json
import pathlib

import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATASETS = {"PneumoniaMNIST (chest X-ray)": "pneumoniamnist", "DermaMNIST (dermatoscopy)": "dermamnist"}
TF = T.Compose([T.Resize((64, 64)), T.ToTensor(),
                T.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x[:3]),
                T.Normalize([0.5] * 3, [0.5] * 3)])
loaded = {}


def load(ds):
    if ds in loaded:
        return loaded[ds]
    m = json.load(open(ROOT / f"results/{ds}_metrics.json"))
    k = m["n_classes"]
    net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, k)
    parts = sorted((ROOT / "models").glob(f"{ds}_resnet18_fp16.pt.part*"), key=lambda f: int(f.suffix[5:]))
    state = torch.load(io.BytesIO(b"".join(f.read_bytes() for f in parts)), map_location="cpu")
    net.load_state_dict({kk: v.float() for kk, v in state.items()})
    net.eval()
    ex = sorted((ROOT / "demo/examples" / ds).glob("*.png"))
    loaded[ds] = (net, m, ex)
    return loaded[ds]


def predict(ds_label, img):
    ds = DATASETS[ds_label]
    net, m, _ = load(ds)
    if img is None:
        return None, None, ""
    x = TF(Image.fromarray(img).convert("RGB" if ds == "dermamnist" else "L")).unsqueeze(0)
    with torch.no_grad():
        logits = net(x)[0]
    labels = [m["labels"][str(i)] for i in range(m["n_classes"])]
    raw = torch.softmax(logits, 0).numpy()
    cal = torch.softmax(logits / m["temperature"], 0).numpy()
    qhat = m["conformal"]["LAC"]["qhat"]
    in_set = [labels[i] for i in np.argsort(-cal) if cal[i] >= 1 - qhat]
    set_text = ("**90% prediction set:** " + (", ".join(in_set) if in_set else "empty (no class reaches the threshold)")
                + f"\n\nA class is kept when its calibrated probability is at least {1 - qhat:.3f} "
                "(threshold from split conformal prediction on the calibration half of the validation split). "
                "Empirical coverage on the whole test split: "
                f"{100 * m['conformal']['LAC']['coverage']:.1f}% (target 90%). Coverage per class can be much "
                "lower: see the README. For an uploaded image that does not come from this dataset, "
                "there is no coverage guarantee at all.")
    return ({l: float(p) for l, p in zip(labels, raw)}, {l: float(p) for l, p in zip(labels, cal)}, set_text)


def examples_for(ds_label):
    _, _, ex = load(DATASETS[ds_label])
    return gr.update(samples=[[str(p)] for p in ex])


with gr.Blocks(title="Medical AI reliability") as app:
    gr.Markdown("# How much should you trust this prediction?\n"
                "ResNet-18 trained on MedMNIST (64 x 64 images). Raw softmax, temperature-scaled probabilities, "
                "and a conformal prediction set. Research demo, not a medical device.")
    ds = gr.Radio(list(DATASETS), value=list(DATASETS)[0], label="Dataset")
    with gr.Row():
        img = gr.Image(label="Image (test split examples below)", height=256)
        with gr.Column():
            raw = gr.Label(label="Raw softmax")
            cal = gr.Label(label="After temperature scaling")
    pset = gr.Markdown()
    ex = gr.Examples([[str(p)] for p in sorted((ROOT / "demo/examples/pneumoniamnist").glob("*.png"))], inputs=img,
                     label="Test-split examples")
    img.change(predict, [ds, img], [raw, cal, pset])
    ds.change(examples_for, ds, ex.dataset)
    ds.change(predict, [ds, img], [raw, cal, pset])  # re-score the current image with the selected model

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7864)
