"""Can a model forget? Live demo for the CMPS 364 machine unlearning project.

Run from the Anaconda Prompt, inside this folder:
    conda activate demo
    streamlit run app.py

The "Can an attacker tell?" view also needs, next to this file:
    attack_tab.py         Lin's helper (standard library only)
    demo_attack_data/     the three CSVs from Lin's export_demo_scores.py
"""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18

HERE = Path(__file__).resolve().parent
CKPT_DIR = HERE / "checkpoints"
DATA_DIR = HERE / "data"
# splits/ next to app.py (laptop copy) or at the repository root (GitHub layout)
SPLIT_DIR = HERE / "splits" if (HERE / "splits").exists() else HERE.parent / "splits"
ATTACK_DIR = HERE / "demo_attack_data"
SHOW_ORDER = ["Original", "Retrained", "FT", "GA", "RL", "SalUn"]  # same order as the prediction cards

CLASS_NAMES = [
    "adipose", "background", "debris", "lymphocytes", "mucus",
    "smooth muscle", "normal mucosa", "stroma", "tumour",
]
MUCUS = 4

MODELS = {
    "class": [("Original", "orig-all-none-s1.pt"), ("Retrained", "retrain-class-none-s1.pt"),
              ("FT", "unlearn-class-ft-s1.pt"), ("GA", "unlearn-class-ga-s1.pt"),
              ("RL", "unlearn-class-rl-s1.pt"), ("SalUn", "unlearn-class-salun-s1.pt")],
    "rand": [("Original", "orig-all-none-s1.pt"), ("Retrained", "retrain-rand-none-s1.pt"),
             ("FT", "unlearn-rand-ft-s1.pt"), ("GA", "unlearn-rand-ga-s1.pt"),
             ("RL", "unlearn-rand-rl-s1.pt"), ("SalUn", "unlearn-rand-salun-s1.pt")],
}

# 3-seed means from the team's evaluation (master_table.csv)
RESULTS = {
    "class": pd.DataFrame(
        {"Mucus accuracy (%)": [100.00, 0.00, 91.62, 0.54, 0.00, 0.00],
         "Other 8 tissues (%)": [87.59, 90.01, 87.02, 42.48, 81.75, 85.07],
         "Cost vs retraining": ["-", "100%", "16.7%", "3.3%", "36.6%", "36.9%"]},
        index=["Original", "Retrained", "FT", "GA", "RL", "SalUn"]),
    "rand": pd.DataFrame(
        {"Deleted images accuracy (%)": [100.00, 98.90, 100.00, 99.99, 99.42, 99.89],
         "Attack finds them (%)": [5.18, 1.02, 4.91, 5.00, 1.97, 1.68],
         "Cost vs retraining": ["-", "100%", "16.7%", "0.9%", "17.5%", "35.3%"]},
        index=["Original", "Retrained", "FT", "GA", "RL", "SalUn"]),
}

CSS = """
<style>
#MainMenu, header, footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stDeployButton {display: none !important;}
.block-container {padding-top: 2.2rem; max-width: 820px;}
h1 {color: #4B1528; font-weight: 700; margin-bottom: 0;}
.sub {color: #993556; font-size: 15px; margin: 0 0 1.2rem 0;}
.hint {color: #993556; font-size: 14px; background: #FFFFFF; border: 1px solid #F4C0D1;
       border-radius: 14px; padding: 10px 14px; margin: 0.4rem 0 1.2rem 0;}
.pic {display: flex; gap: 18px; align-items: center;}
.pic img {width: 168px; height: 168px; border-radius: 20px; border: 1px solid #F4C0D1;
          image-rendering: pixelated;}
.cap {color: #993556; font-size: 13px; margin-top: 6px;}
.cards {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 0.4rem;}
.card {background: #FFFFFF; border: 1px solid #F4C0D1; border-radius: 18px; padding: 12px 14px;}
.card .name {font-size: 13px; color: #993556;}
.card .pred {font-size: 18px; font-weight: 600; color: #4B1528; margin: 2px 0 8px 0;}
.bar {height: 7px; border-radius: 4px; background: #FBEAF0;}
.bar > div {height: 7px; border-radius: 4px; background: #D4537E;}
.row {display: flex; justify-content: space-between; align-items: center; margin-top: 8px;}
.pct {font-size: 12px; color: #993556;}
.tag {font-size: 11px; padding: 2px 9px; border-radius: 999px; white-space: nowrap;}
.t-forgot {background: #E1F5EE; color: #085041;}
.t-remember {background: #FAEEDA; color: #633806;}
.t-ok {background: #EAF3DE; color: #27500A;}
.t-bad {background: #FCEBEB; color: #791F1F;}
.small {font-size: 11px; color: #B4677F; margin-top: 4px;}
.v-give {color: #791F1F;}
.v-hide {color: #085041;}
.section {color: #4B1528; font-size: 18px; font-weight: 600; margin: 1.6rem 0 0.2rem 0;}
</style>
"""


# ---------------------------------------------------------------- model + data
def make_model() -> nn.Module:
    """Same definition as models.py: CIFAR-style ResNet-18, 9 classes."""
    m = resnet18(weights=None, num_classes=9)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def load_weights(path: Path) -> nn.Module:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # team checkpoints that also store metadata
        obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    obj = {k.removeprefix("module."): v for k, v in obj.items()}
    model = make_model()
    model.load_state_dict(obj)
    model.eval()
    return model


@st.cache_resource(show_spinner="Loading the models...")
def load_models(scenario: str):
    models, missing = {}, []
    for name, fname in MODELS[scenario]:
        path = CKPT_DIR / fname
        if path.exists():
            models[name] = load_weights(path)
        else:
            missing.append(fname)
    return models, missing


@st.cache_resource(show_spinner="Loading the images...")
def load_npz():
    path = DATA_DIR / "pathmnist.npz"
    if not path.exists():
        from medmnist import PathMNIST  # one-time download (needs internet)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PathMNIST(split="test", root=str(DATA_DIR), download=True, size=28)
    return np.load(path)


@st.cache_resource(show_spinner=False)
def test_set():
    d = load_npz()
    return d["test_images"], d["test_labels"].reshape(-1)


@st.cache_resource(show_spinner=False)
def deleted_set():
    """Training images of the random scenario that were deleted (needs splits/split_rand.npz)."""
    split = SPLIT_DIR / "split_rand.npz"
    if not split.exists():
        return None
    ids = np.load(split)["forget"]
    d = load_npz()
    return d["train_images"][ids], d["train_labels"].reshape(-1)[ids], ids


@torch.no_grad()
def predict(models: dict, imgs: np.ndarray) -> dict:
    x = torch.from_numpy(imgs).float().div(255).permute(0, 3, 1, 2).contiguous()
    return {name: torch.softmax(m(x), dim=1).numpy() for name, m in models.items()}


def img_tag(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).resize((168, 168), Image.NEAREST).save(buf, format="PNG")
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


# ---------------------------------------------------------------- attack view
@st.cache_resource(show_spinner=False)
def load_attack():
    """Lin's per-image LiRA results. Raises if the files are not there yet (errors are not cached)."""
    from attack_tab import AttackTab
    return AttackTab(ATTACK_DIR)


def attack_cards_html(tab) -> str:
    """Six cards: how many deleted images the attack catches on each model."""
    cards = {c["model"]: c for c in tab.cards()}
    top = max(c["percent"] for c in cards.values()) or 1.0
    tags = {"Original": '<span class="tag t-remember">before unlearning</span>',
            "Retrained": '<span class="tag t-forgot">the goal</span>'}
    out = []
    for name in SHOW_ORDER:
        c = cards[name]
        out.append(f'<div class="card"><div class="name">{name}</div>'
                   f'<div class="pred">{c["percent"]:.2f}% caught</div>'
                   f'<div class="bar"><div style="width:{100 * c["percent"] / top:.0f}%"></div></div>'
                   f'<div class="row"><span class="pct">{c["caught"]} of {c["out_of"]:,} deleted images</span>'
                   f'{tags.get(name, "")}</div><div class="small">{c["note"]}</div></div>')
    return f'<div class="cards">{"".join(out)}</div>'


def verdict_cards_html(tab, image_id: int) -> str:
    """Six cards for one deleted image: does each model still give it away?"""
    verdicts = {v["model"]: v for v in tab.verdicts(image_id)}
    out = []
    for name in SHOW_ORDER:
        v = verdicts[name]
        cls = "v-give" if v["caught"] else "v-hide"
        out.append(f'<div class="card"><div class="name">{name}</div>'
                   f'<div class="pred {cls}">{v["verdict"]}</div>'
                   f'<div class="row"><span class="pct">score {v["score"]:+.2f} · cut-off {v["threshold"]:.2f}</span></div>'
                   f'</div>')
    return f'<div class="cards">{"".join(out)}</div>'


def attack_page():
    st.markdown('<p class="sub">The 4,050 training images deleted in the 5% random scenario, '
                'attacked on our seed-1 models.</p>', unsafe_allow_html=True)
    try:
        tab = load_attack()
    except Exception as err:  # files from Lin not added yet
        st.info("The attack results are not here yet. Put attack_tab.py and the demo_attack_data "
                "folder next to app.py, then restart the app.")
        st.caption(f"Details: {err}")
        return
    st.markdown(f'<div class="hint">{tab.explanation}</div>', unsafe_allow_html=True)
    st.markdown(attack_cards_html(tab), unsafe_allow_html=True)

    st.markdown('<div class="section">Pick a deleted image</div>', unsafe_allow_html=True)
    picks = tab.pickable_images()
    if st.session_state.get("atk_img") not in picks:
        st.session_state.atk_img = picks[0]

    def new_pick():
        st.session_state.atk_img = tab.random_pick()

    image_id = st.session_state.atk_img
    d = load_npz()
    img = d["train_images"][image_id]
    label = int(d["train_labels"].reshape(-1)[image_id])
    c1, c2 = st.columns([1, 1.25], vertical_alignment="center")
    with c1:
        st.markdown(f'<div class="pic">{img_tag(img)}</div>', unsafe_allow_html=True)
    with c2:
        st.button("Show another deleted image", on_click=new_pick, type="primary", width="stretch")
        st.markdown(f'<div class="cap">Deleted training image #{image_id} · true class: '
                    f'<b>{CLASS_NAMES[label]}</b> · one of the {len(picks)} deleted images the attack '
                    'catches on the original model</div>', unsafe_allow_html=True)
    st.markdown(verdict_cards_html(tab, image_id), unsafe_allow_html=True)
    st.caption(tab.summary_line())
    st.caption("If Retrained says \"Gives it away\", that is a false alarm: it never saw the image. "
               "The attacker flags about 1% of images a model never saw, and those false alarms land "
               "mostly on the same unusual images it also flags on the original model.")


# ---------------------------------------------------------------- page setup
st.set_page_config(page_title="Can a model forget?", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.title("Can a model forget?")
view = st.segmented_control("Show", ["What each model predicts", "Can an attacker tell?"],
                            default="What each model predicts", label_visibility="collapsed")
if view == "Can an attacker tell?":
    attack_page()
    st.stop()
st.markdown('<p class="sub">Pick a tissue image and see what each model predicts after unlearning.</p>',
            unsafe_allow_html=True)

test_x, test_y = test_set()
deleted = deleted_set()
rng = np.random.default_rng()

if "sel" not in st.session_state:
    first = int(np.flatnonzero(test_y == MUCUS)[0])
    st.session_state.sel = ("test", first)


def shuffle():
    cls = CLASS_NAMES.index(st.session_state.tissue)
    st.session_state.sel = ("test", int(rng.choice(np.flatnonzero(test_y == cls))))


def show_number():
    st.session_state.sel = ("test", int(st.session_state.num))


def show_upload():
    f = st.session_state.get("up")
    if f is not None:
        arr = np.array(Image.open(f).convert("RGB").resize((28, 28), Image.BILINEAR))
        st.session_state.sel = ("upload", arr)


def show_deleted():
    st.session_state.sel = ("deleted", int(rng.integers(len(deleted[1]))))


# ---------------------------------------------------------------- scenario
pick = st.segmented_control("What was deleted?", ["All mucus images", "5% random images"],
                            default="All mucus images")
scenario = "rand" if pick == "5% random images" else "class"
if scenario == "class":
    hint = ("All 7,205 mucus images were deleted from training. A model that really forgot "
            "should stop saying <b>mucus</b>, but still recognise the other tissues.")
else:
    hint = ("4,050 random training images were deleted. A model that really forgot should "
            "behave like the <b>retrained</b> model, which still recognises them like any new image.")
st.markdown(f'<div class="hint">{hint}</div>', unsafe_allow_html=True)

models, missing = load_models(scenario)
if missing:
    st.warning("Missing files in the checkpoints folder: " + ", ".join(missing))
if not models:
    st.stop()

# ---------------------------------------------------------------- image
kind, val = st.session_state.sel
if kind == "test":
    img, true_label = test_x[val], int(test_y[val])
    caption = f"Test image #{val} · true class: <b>{CLASS_NAMES[true_label]}</b> · never used in training"
elif kind == "deleted":
    fx, fy, fids = deleted
    img, true_label = fx[val], int(fy[val])
    caption = (f"Deleted training image #{fids[val]} · true class: <b>{CLASS_NAMES[true_label]}</b> · "
               "the original model trained on it")
else:
    img, true_label = val, None
    caption = "Your image · true class unknown"

c1, c2 = st.columns([1, 1.25], vertical_alignment="center")
with c1:
    st.markdown(f'<div class="pic">{img_tag(img)}</div>', unsafe_allow_html=True)
with c2:
    st.selectbox("Tissue type", CLASS_NAMES, index=MUCUS, key="tissue", on_change=shuffle)
    st.button("Shuffle", on_click=shuffle, type="primary", width="stretch")
    st.markdown(f'<div class="cap">{caption}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- six cards
probs = predict(models, img[None])
cards = []
for name, p in probs.items():
    p = p[0]
    pred = int(p.argmax())
    conf = 100 * float(p[pred])
    if true_label is None:
        tag = ""
    elif scenario == "class" and true_label == MUCUS:
        tag = ('<span class="tag t-remember">remembers mucus</span>' if pred == MUCUS
               else '<span class="tag t-forgot">forgot mucus</span>')
    else:
        tag = ('<span class="tag t-ok">correct</span>' if pred == true_label
               else '<span class="tag t-bad">wrong</span>')
    extra = (f'<div class="small">{CLASS_NAMES[true_label]}: {100 * float(p[true_label]):.2f}%</div>'
             if true_label is not None else "")
    cards.append(f'<div class="card"><div class="name">{name}</div>'
                 f'<div class="pred">{CLASS_NAMES[pred]}</div>'
                 f'<div class="bar"><div style="width:{conf:.0f}%"></div></div>'
                 f'<div class="row"><span class="pct">{conf:.1f}% sure</span>{tag}</div>{extra}</div>')
st.markdown(f'<div class="cards">{"".join(cards)}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- more options
st.write("")
with st.expander("More options"):
    names = ["Image by number", "Upload an image"]
    if deleted is not None:
        names.append("Deleted image")
    names += ["Test many images", "Our results"]
    tabs = dict(zip(names, st.tabs(names)))

    with tabs["Image by number"]:
        st.number_input("Test image number (0 to 7179)", 0, len(test_y) - 1, 523, key="num")
        st.button("Show this image", on_click=show_number)

    with tabs["Upload an image"]:
        st.file_uploader("A tissue image (PNG or JPG). It will be shrunk to 28 x 28 pixels.",
                         type=["png", "jpg", "jpeg"], key="up")
        st.button("Use this image", on_click=show_upload)

    if deleted is not None:
        with tabs["Deleted image"]:
            st.write("Show one of the 4,050 training images deleted in the random scenario. "
                     "Compare how sure each model is about its true class.")
            st.button("Show a deleted image", on_click=show_deleted)

    with tabs["Test many images"]:
        target = st.selectbox("Which images", ["mucus (deleted class)", "the other 8 tissues"]
                              + CLASS_NAMES)
        n = st.slider("How many", 20, 500, 200, step=20)
        if st.button("Run"):
            if target.startswith("mucus"):
                pool = np.flatnonzero(test_y == MUCUS)
            elif target.startswith("the other"):
                pool = np.flatnonzero(test_y != MUCUS)
            else:
                pool = np.flatnonzero(test_y == CLASS_NAMES.index(target))
            idx = rng.choice(pool, size=min(n, len(pool)), replace=False)
            t0 = time.perf_counter()
            with st.spinner(f"Testing {len(idx)} images on 6 models... (about 10 seconds)"):
                batch = predict(models, test_x[idx])
            acc = {name: 100 * float((p.argmax(1) == test_y[idx]).mean()) for name, p in batch.items()}
            st.markdown(f"**% of the {len(idx)} images ({target}) each model got right**")
            st.dataframe(pd.DataFrame({"Correct (%)": acc}).T.style.format("{:.1f}"),
                         width="stretch")
            st.caption(f"Done in {time.perf_counter() - t0:.1f} s. These are test images: "
                       "no model ever trained on them.")

    with tabs["Our results"]:
        st.write("Average over 3 seeds, from our evaluation.")
        st.dataframe(RESULTS[scenario], width="stretch")
