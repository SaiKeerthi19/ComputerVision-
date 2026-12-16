# ShutterSense – An AI Photography Coach

EE P 596 Computer Vision (Autumn 2026) final project · Sai Keerthi Pobba

Give ShutterSense a folder of photos from one shoot and it:

1. **Scores** every photo from 1 to 10 (frozen CLIP ViT-B/32 + a small head trained with EMD loss on AVA ratings)
2. **Picks the best** photo from each group of near-copies (CLIP similarity, complete linkage)
3. **Coaches** – names the camera setting that made a weak photo worse, e.g.
   *"1/15 s at 50 mm is too slow to hand-hold; use 1/50 s or faster"*
4. Tests **"Mistake or Art?"** on 27 controlled photo pairs – does it wrongly flag intentional effects?

Full design: [docs/DESIGN.md](docs/DESIGN.md)

```mermaid
flowchart LR
    P["Folder of photos"] --> S["Score 1–10"]
    P --> G["Group near-copies"]
    P --> C["Read camera settings (EXIF)"]
    S --> O["Best photo per pose + a tip for<br/>every weak photo"]
    G --> O
    C --> O
```

## Results

| Method (1,000 unseen AVA test photos) | Test SRCC |
|---|---|
| Baseline A: 8 classic checks + ridge regression | 0.21 |
| Baseline B: CLIP prompts, no training | 0.21 |
| Ours with ResNet-50 instead of CLIP | 0.45 |
| **Ours: frozen CLIP + trained head** | **0.62** |
| Ours, straight-line head (ablation) | 0.63 |

- **My own shoot (93 photos, Sony α7R V):** 45 pose groups; 16 shots slower than the hand-held limit; 2 flagged blurry; 8 flagged too bright.
- **Controlled pairs:** the coach found 16 of 18 deliberate mistakes and named the right setting; 3 of 9 artistic shots were wrongly flagged.

## Setup (Mac)

```bash
cd ComputerVision-/Shutter_Sense
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Edit `config.yaml` so `my_photos_dir` and `pairs_dir` point to your own photo folders.

## Notebooks (run in order)

| Notebook | What it does |
|---|---|
| `01_data_ava.ipynb` | Download 5,000 AVA photos, split 3,500 / 500 / 1,000 |
| `02_baseline.ipynb` | 8 classic checks + ridge regression; CLIP text-prompt baseline |
| `03_clip_scorer.ipynb` | Train the CLIP scorer (EMD loss); tuning; ablations |
| `04_shuttersense.ipynb` | Score, group and coach my own photos |
| `05_comparison_pairs.ipynb` | Mistake or Art? test on 27 controlled pairs |

Personal photos are not included in this repository, so outputs of notebooks 04 and 05 are cleared. The trained head is in `results/head_best.pt`.
