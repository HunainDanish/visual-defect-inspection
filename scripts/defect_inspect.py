"""Learn-from-good anomaly inspection (PatchCore-style, ResNet-18 features).

  python defect_inspect.py train data/train/good --model model.npz
  python defect_inspect.py evaluate data/test --model model.npz      # test/good + test/<defect>/
  python defect_inspect.py inspect path/or/folder --model model.npz
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SIZE = 256
TF = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class Features(torch.nn.Module):
    def __init__(self):
        super().__init__()
        net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.l2, self.l3 = net.layer2, net.layer3

    @torch.no_grad()
    def forward(self, x):
        f2 = self.l2(self.stem(x))
        f3 = self.l3(f2)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], 1)
        f = F.avg_pool2d(f, 3, 1, 1)  # local neighbourhood context
        return f  # (B, 384, 32, 32)


def images(folder):
    p = Path(folder)
    return [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.suffix.lower() in EXTS)


def load(path):
    return TF(Image.open(path).convert("RGB")).unsqueeze(0)


def patch_scores(net, bank, path):
    f = net(load(path))[0]  # (C, H, W)
    c, h, w = f.shape
    q = f.permute(1, 2, 0).reshape(-1, c)
    d = torch.cdist(q, bank).min(1).values.reshape(h, w)
    return d


def train(a):
    net = Features()
    feats = []
    paths = images(a.folder)
    if len(paths) < 10:
        print(f"warning: only {len(paths)} good images; 30+ recommended")
    # hold out ~20% of good images to calibrate the threshold (images in the bank would score ~0)
    order = np.random.default_rng(0).permutation(len(paths))
    n_cal = max(1, len(paths) // 5) if len(paths) >= 5 else 0
    cal = [paths[i] for i in order[:n_cal]]
    fit = [paths[i] for i in order[n_cal:]]
    for p in fit:
        f = net(load(p))[0]
        feats.append(f.permute(1, 2, 0).reshape(-1, f.shape[0]))
    bank = torch.cat(feats)
    keep = min(len(bank), a.bank_size)
    bank = bank[torch.randperm(len(bank), generator=torch.Generator().manual_seed(0))[:keep]]
    good = [float(patch_scores(net, bank, p).max()) for p in (cal or fit)]
    np.savez_compressed(a.model, bank=bank.numpy(), good=np.array(good))
    print(f"trained on {len(fit)} images, calibrated on {len(cal)}, memory bank {keep} patches, "
          f"good score max {max(good):.3f} -> {a.model}")


def load_model(a):
    m = np.load(a.model)
    bank = torch.from_numpy(m["bank"])
    thr = float(m["good"].max()) * a.sensitivity
    return Features(), bank, thr


def save_heatmap(path, d, out_dir):
    out_dir.mkdir(exist_ok=True)
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    hm = F.interpolate(d[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].numpy()
    hm = (np.clip(hm / (hm.max() + 1e-6), 0, 1) * 255).astype(np.uint8)
    red = np.zeros((SIZE, SIZE, 3), np.uint8)
    red[..., 0] = hm
    Image.blend(img, Image.fromarray(red), 0.45).save(out_dir / f"{path.parent.name}_{path.stem}.png")


def inspect(a):
    net, bank, thr = load_model(a)
    for p in images(a.folder):
        try:
            s = float(patch_scores(net, bank, p).max())
            verdict = "REJECT" if s > thr else "PASS"
        except Exception as e:  # fail safe: any error rejects
            s, verdict = float("nan"), f"REJECT (error: {e})"
        print(f"{verdict:6s} {s:7.3f}  {p}")


def evaluate(a):
    net, bank, thr = load_model(a)
    root = Path(a.folder)
    stats, times = {}, []
    good_n = good_rej = bad_n = bad_pass = 0
    for p in images(root):
        label = p.parent.name
        t = time.perf_counter()
        d = patch_scores(net, bank, p)
        times.append(time.perf_counter() - t)
        reject = float(d.max()) > thr
        if label == "good":
            good_n += 1
            good_rej += reject
        else:
            bad_n += 1
            bad_pass += not reject
            n, k = stats.get(label, (0, 0))
            stats[label] = (n + 1, k + reject)
        if reject or label != "good":
            save_heatmap(p, d, Path("heatmaps"))
    print(f"threshold {thr:.3f} (sensitivity {a.sensitivity})")
    print(f"escape rate (defective passed): {bad_pass}/{bad_n} = {100 * bad_pass / max(bad_n, 1):.2f}%")
    print(f"false reject rate (good rejected): {good_rej}/{good_n} = {100 * good_rej / max(good_n, 1):.2f}%")
    for label, (n, k) in sorted(stats.items()):
        print(f"  {label:20s} detected {k}/{n} ({100 * k / n:.0f}%)")
    print(f"time per image: mean {1000 * np.mean(times):.0f} ms, max {1000 * np.max(times):.0f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "evaluate", "inspect"])
    ap.add_argument("folder")
    ap.add_argument("--model", default="model.npz")
    ap.add_argument("--bank-size", type=int, default=20000)
    ap.add_argument("--sensitivity", type=float, default=1.2,
                    help="threshold = max good score x this; lower = stricter")
    a = ap.parse_args()
    {"train": train, "evaluate": evaluate, "inspect": inspect}[a.cmd](a)


if __name__ == "__main__":
    main()
