# Live demo: Can a model forget?

This is the small app we showed at the poster session. It runs on a normal laptop (no GPU, and no internet once the
data is downloaded). You pick a tissue image and see what our six seed-1 models predict, side by side: Original,
Retrained, FT, GA, RL and SalUn.

## What you need

```
demo/
├── app.py
├── requirements.txt
├── .streamlit/config.toml    the page colours
├── attack_tab.py             Lin's helper for the "Can an attacker tell?" view
├── demo_attack_data/         per-image LiRA scores (seed 1), made by export_demo_scores.py
├── export_demo_scores.py     Lin's script that makes demo_attack_data/ from the evaluation results
├── make_poster_figs.py       makes the poster's tissue tiles (Fig. 1) and a deleted-mucus example
├── checkpoints/              the 11 seed-1 .pt files from our Google Drive (not on GitHub)
└── data/                     pathmnist.npz, downloaded by itself the first time
```

Put these checkpoints in `checkpoints/`: `orig-all-none-s1.pt`, `retrain-rand-none-s1.pt`,
`retrain-class-none-s1.pt`, and `unlearn-{rand,class}-{ft,ga,rl,salun}-s1.pt`.
The "Deleted image" tab also uses `splits/split_rand.npz` from the main folder of this repo.
`demo_attack_data/` is already in the repo (1.3 MB). Its numbers match the frozen results table exactly
(seed 1: Original 5.41%, FT 4.91%, GA 4.96%, RL 2.07%, SalUn 1.73%, Retrained 1.19%).

## Setup (only once)

We used Anaconda on Windows:

```
conda create -n demo python=3.12 -y
conda activate demo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run it

```
conda activate demo
cd demo
streamlit run app.py
```

The page opens in the browser at http://localhost:8501. To stop it, press Ctrl+C in the terminal.

## What you can do on the page

1. Choose what the models forgot: all mucus images, or 5% random images.
2. Pick a tissue type (or press Shuffle) and see the six predictions and how sure each model is.
3. Under "More options": pick a test image by number, upload your own image, look at an image that was deleted,
   test all six models on 20 to 500 images at once, or see our 3-seed results.
4. "Can an attacker tell?": how many of the 4,050 deleted images the LiRA attack still catches on each seed-1
   model (at a 1% false-alarm rate), and, for one deleted image at a time, which models still give it away.
   These are seed-1 numbers (for example 5.41% for the original model); the report gives the 3-seed means.
