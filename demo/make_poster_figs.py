"""Makes the two poster pictures from the files the demo already uses.

    fig1_pathmnist_tiles.png   one training image of each of the 9 classes, left to right (Fig. 1)
    fig5_deleted_mucus.png     one deleted mucus training image, enlarged (Fig. 5)
    fig5_predictions.txt       what each mucus-scenario model (seed 1) predicts for that image

Run it inside the demo folder (the one with checkpoints/, data/ and splits/):
    conda activate demo
    python make_poster_figs.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASS_NAMES = ["adipose", "background", "debris", "lymphocytes", "mucus",
               "smooth muscle", "normal mucosa", "stroma", "tumour"]
MUCUS = 4
MODELS = [("Original", "orig-all-none-s1.pt"), ("Retrained", "retrain-class-none-s1.pt"),
          ("FT", "unlearn-class-ft-s1.pt"), ("GA", "unlearn-class-ga-s1.pt"),
          ("RL", "unlearn-class-rl-s1.pt"), ("SalUn", "unlearn-class-salun-s1.pt")]
SPLIT_DIR = HERE / "splits" if (HERE / "splits").exists() else HERE.parent / "splits"


def enlarge(arr: np.ndarray, size: int) -> Image.Image:
    """Nearest-neighbour, so the 28 x 28 pixels stay sharp when printed."""
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


def fig1(x: np.ndarray, y: np.ndarray, out: Path, seed: int = 364) -> list[int]:
    rng = np.random.default_rng(seed)
    size, gap = 336, 24
    strip = Image.new("RGBA", (9 * size + 8 * gap, size), (0, 0, 0, 0))
    picked = []
    for c in range(9):
        i = int(rng.choice(np.flatnonzero(y == c)))
        picked.append(i)
        strip.paste(enlarge(x[i], size), (c * (size + gap), 0))
    strip.save(out)
    return picked


def fig5(x: np.ndarray, forget: np.ndarray, out_png: Path, out_txt: Path, seed: int = 364) -> None:
    import torch
    from torch import nn
    from torchvision.models import resnet18

    def make_model() -> nn.Module:  # same definition as models.py and app.py
        m = resnet18(weights=None, num_classes=9)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        return m

    def load_weights(path: Path) -> nn.Module:
        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            for key in ("state_dict", "model_state_dict", "model"):
                if key in obj and isinstance(obj[key], dict):
                    obj = obj[key]
                    break
        obj = {k.removeprefix("module."): v for k, v in obj.items()}
        model = make_model()
        model.load_state_dict(obj)
        return model.eval()

    models = {name: load_weights(HERE / "checkpoints" / fname) for name, fname in MODELS}
    cand = np.random.default_rng(seed).permutation(forget)[:512]  # 512 random deleted mucus images
    xb = torch.from_numpy(x[cand]).float().div(255).permute(0, 3, 1, 2).contiguous()
    with torch.no_grad():
        probs = {name: torch.softmax(m(xb), dim=1).numpy() for name, m in models.items()}
    says_mucus = {name: p.argmax(1) == MUCUS for name, p in probs.items()}
    # the typical pattern: before unlearning and FT still say mucus; retraining, GA, RL and SalUn do not
    typical = (says_mucus["Original"] & says_mucus["FT"] & ~says_mucus["Retrained"]
               & ~says_mucus["GA"] & ~says_mucus["RL"] & ~says_mucus["SalUn"])
    print(f"{typical.sum()} of {len(cand)} random deleted mucus images show the typical pattern.")
    if not typical.any():
        print("No typical image found: nothing written for Fig. 5.")
        return
    k = int(np.flatnonzero(typical)[0])
    image_id = int(cand[k])
    enlarge(x[image_id], 600).save(out_png)
    lines = [f"Deleted mucus training image #{image_id} (mucus scenario, seed-1 models)", ""]
    for name, _ in MODELS:
        p = probs[name][k]
        pred = int(p.argmax())
        lines.append(f"{name:10s} says {CLASS_NAMES[pred]:14s} ({100 * p[pred]:.1f}% sure)")
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    d = np.load(HERE / "data" / "pathmnist.npz")
    x, y = d["train_images"], d["train_labels"].reshape(-1)

    picked = fig1(x, y, HERE / "fig1_pathmnist_tiles.png")
    print("Fig. 1 saved: fig1_pathmnist_tiles.png (training images "
          + ", ".join(f"#{i}" for i in picked) + ")")
    print("  left to right: " + ", ".join(CLASS_NAMES) + "\n")

    split = SPLIT_DIR / "split_class.npz"
    if not split.exists():
        print(f"Fig. 5 skipped: {split} not found (copy the splits folder next to this script).")
        return
    forget = np.load(split)["forget"]  # all 7,205 mucus training images that were deleted
    fig5(x, forget, HERE / "fig5_deleted_mucus.png", HERE / "fig5_predictions.txt")
    print("\nFig. 5 saved: fig5_deleted_mucus.png and fig5_predictions.txt")


if __name__ == "__main__":
    main()
