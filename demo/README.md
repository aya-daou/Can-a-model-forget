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
├── checkpoints/              the 11 seed-1 .pt files from our Google Drive (not on GitHub)
└── data/                     pathmnist.npz, downloaded by itself the first time
```

Put these checkpoints in `checkpoints/`: `orig-all-none-s1.pt`, `retrain-rand-none-s1.pt`,
`retrain-class-none-s1.pt`, and `unlearn-{rand,class}-{ft,ga,rl,salun}-s1.pt`.
The "Deleted image" tab also uses `splits/split_rand.npz` from the main folder of this repo.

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
