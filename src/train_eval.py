"""Train a classifier on a MedMNIST dataset, then measure calibration and
split-conformal prediction on the official test split.

Data splits (all official MedMNIST splits):
- train: model fitting
- val, first half (seeded shuffle): epoch selection
- val, second half: temperature scaling and conformal calibration
- test: every reported number

Usage: python src/train_eval.py --dataset dermamnist --epochs 12
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from medmnist import INFO
import medmnist
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T

from metrics import (ece, reliability_bins, fit_temperature, conformal_threshold_lac,
                     conformal_threshold_aps, sets_lac, sets_aps, set_stats)

p = argparse.ArgumentParser()
p.add_argument("--dataset", default="dermamnist")
p.add_argument("--size", type=int, default=64)
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--alpha", type=float, default=0.1)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", default="results")
args = p.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.set_num_threads(os.cpu_count())
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

info = INFO[args.dataset]
n_classes = len(info["label"])
DataClass = getattr(medmnist, info["python_class"])
root = os.path.expanduser("~/.medmnist")
os.makedirs(root, exist_ok=True)

mean, std = [0.5] * 3, [0.5] * 3
train_tf = T.Compose([T.ToTensor(), T.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),
                      T.RandomHorizontalFlip(), T.RandomRotation(10), T.Normalize(mean, std)])
eval_tf = T.Compose([T.ToTensor(), T.Lambda(lambda x: x.repeat(3, 1, 1) if x.shape[0] == 1 else x),
                     T.Normalize(mean, std)])

train = DataClass(split="train", transform=train_tf, download=True, size=args.size, root=root)
val = DataClass(split="val", transform=eval_tf, download=True, size=args.size, root=root)
test = DataClass(split="test", transform=eval_tf, download=True, size=args.size, root=root)

rng = np.random.RandomState(args.seed)
perm = rng.permutation(len(val))
half = len(val) // 2
sel_idx, cal_idx = perm[:half], perm[half:]
val_sel, val_cal = Subset(val, sel_idx), Subset(val, cal_idx)

dl = lambda ds, sh: DataLoader(ds, batch_size=args.bs, shuffle=sh, num_workers=0)

model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, n_classes)
model = model.to(DEVICE)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)


def logits_of(ds):
    model.eval()
    outs, ys = [], []
    with torch.no_grad():
        for x, y in dl(ds, False):
            outs.append(model(x.to(DEVICE)).cpu())
            ys.append(torch.as_tensor(y).view(-1))
    return torch.cat(outs), torch.cat(ys).long()


history, best, best_state = [], 1e9, None
for ep in range(args.epochs):
    model.train()
    t0, tot, n = time.time(), 0.0, 0
    for x, y in dl(train, True):
        y = torch.as_tensor(y).view(-1).long().to(DEVICE)
        opt.zero_grad()
        loss = F.cross_entropy(model(x.to(DEVICE)), y)
        loss.backward()
        opt.step()
        tot += loss.item() * len(y)
        n += len(y)
    sched.step()
    lg, yy = logits_of(val_sel)
    vl = F.cross_entropy(lg, yy).item()
    va = (lg.argmax(1) == yy).float().mean().item()
    history.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": vl, "val_acc": va,
                    "sec": round(time.time() - t0, 1)})
    print(history[-1], flush=True)
    if vl < best:
        best, best_state = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
os.makedirs(args.out, exist_ok=True)
torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"{args.out}/{args.dataset}_resnet18.pt")

cal_lg, cal_y = logits_of(val_cal)
te_lg, te_y = logits_of(test)
T_opt = fit_temperature(cal_lg, cal_y)

res = {"dataset": args.dataset, "n_classes": n_classes, "labels": info["label"],
       "license": info["license"], "image_size": args.size, "seed": args.seed,
       "n_train": len(train), "n_val_select": len(val_sel), "n_cal": len(val_cal),
       "n_test": len(test), "epochs": args.epochs,
       "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
       "history": history, "temperature": T_opt, "alpha": args.alpha}

y_np = te_y.numpy()
for name, temp in [("uncalibrated", 1.0), ("temperature_scaled", T_opt)]:
    pr = F.softmax(te_lg / temp, 1).numpy()
    res[name] = {
        "accuracy": float((pr.argmax(1) == y_np).mean()),
        "nll": float(F.cross_entropy(te_lg / temp, te_y).item()),
        "ece_15bins": float(ece(pr, y_np)),
        "reliability": reliability_bins(pr, y_np),
    }

from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix
pr_te = F.softmax(te_lg / T_opt, 1).numpy()
if n_classes == 2:
    res["auc"] = float(roc_auc_score(y_np, pr_te[:, 1]))
else:
    res["auc_macro_ovr"] = float(roc_auc_score(y_np, pr_te, multi_class="ovr", average="macro"))
res["balanced_accuracy"] = float(balanced_accuracy_score(y_np, pr_te.argmax(1)))
res["confusion_matrix"] = confusion_matrix(y_np, pr_te.argmax(1)).tolist()

pr_cal = F.softmax(cal_lg / T_opt, 1).numpy()
cy = cal_y.numpy()
qhat_lac = conformal_threshold_lac(pr_cal, cy, args.alpha)
qhat_aps = conformal_threshold_aps(pr_cal, cy, args.alpha, rng=np.random.RandomState(args.seed))
res["conformal"] = {
    "LAC": {"qhat": float(qhat_lac), **set_stats(sets_lac(pr_te, qhat_lac), y_np, n_classes)},
    "APS": {"qhat": float(qhat_aps),
            **set_stats(sets_aps(pr_te, qhat_aps, rng=np.random.RandomState(args.seed + 1)), y_np, n_classes)},
}
with open(f"{args.out}/{args.dataset}_metrics.json", "w") as f:
    json.dump(res, f, indent=2)
np.savez(f"{args.out}/{args.dataset}_test_probs.npz", probs=pr_te, y=y_np, cal_probs=pr_cal, cal_y=cy)
print(json.dumps({k: v for k, v in res.items() if k not in ("history", "uncalibrated", "temperature_scaled")}, indent=1))
print("ECE before/after:", res["uncalibrated"]["ece_15bins"], res["temperature_scaled"]["ece_15bins"])
