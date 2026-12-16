# ShutterSense – Design Document

**EE P 596 Computer Vision: Classical and Deep Methods · Final project · Sai Keerthi Pobba**

ShutterSense is an AI photography coach. Give it a folder of photos from one shoot and it
(1) scores every photo from 1 to 10, (2) keeps the best photo of each group of near-copies, and
(3) explains which camera setting made the weak photos worse – unless the "flaw" was done on
purpose ("Mistake or Art?").

---

## 1. Goals and non-goals

| | |
|---|---|
| **Goal 1 – Score** | Predict a 1–10 score that ranks photos the way people do (AVA votes) |
| **Goal 2 – Pick the best** | Group near-copies of one scene and keep the highest-scoring photo |
| **Goal 3 – Coach** | Name the camera setting to change (shutter, ISO, aperture, mode) |
| **Goal 4 – Mistake or Art?** | Measure how often intentional effects get wrongly flagged as errors |
| **Non-goals** | Editing photos, RAW processing, real-time use on the camera, a web app (future work) |

---

## 2. Environment

| Item | Choice | Why |
|---|---|---|
| Machine | Local Mac | Training only touches a small head, so no cloud GPU is needed |
| Language | Python 3.10+ in Jupyter notebooks | Course standard; shows outputs for the report |
| Deep learning | PyTorch, using the Mac GPU (`mps`) when available, otherwise CPU | Works out of the box on Apple Silicon |
| CLIP | `openai/clip-vit-base-patch32` from Hugging Face `transformers` | Same model named in the proposal |
| Classic CV | OpenCV, NumPy, scikit-image | Filters, histograms, Canny, Hough, noise estimate |
| Baseline model | scikit-learn `Ridge` | Linear regression with a small penalty |
| EXIF | Pillow (`exifread` as fallback) | Reads shutter, aperture, ISO, focal length, mode |
| Camera | Sony α7R V, full-frame, 61 MP, JPEG + RAW (.ARW) | Use the **JPEGs**; they carry the same EXIF and need no RAW decoding |

---

## 3. System overview

```mermaid
flowchart LR
    subgraph TRAIN["Offline: learn what 'good' looks like"]
        AVA["AVA sample<br/>5,000 photos + votes"] --> SPLIT["Split<br/>3,500 / 500 / 1,000"]
        SPLIT --> CF["CLIP features<br/>512 numbers per photo"]
        CF --> HEAD["Train small head<br/>EMD loss"]
        SPLIT --> BF["8 classic checks"] --> RIDGE["Ridge regression<br/>baseline"]
    end

    subgraph USE["Online: coach one shoot"]
        MY["My Seattle photos<br/>~50 JPEGs"] --> S["1. Score"]
        MY --> G["2. Group near-copies"]
        MY --> C["3. Read EXIF + measure<br/>blur, exposure, noise"]
        S --> PICK["Keep best per group"]
        G --> PICK
        C --> TIP["Camera-settings tip"]
        PICK --> OUT["Top 10 + a tip for<br/>every rejected photo"]
        TIP --> OUT
    end

    HEAD -. trained weights .-> S
```

**In plain words:** the left side is done once – the model learns from 5,000 photos that real
people rated. The right side is what a photographer would use: drop in a shoot, get back the best
shots and a reason for each rejected one.

---

## 4. Code architecture

```
Shutter_Sense/
├── README.md
├── requirements.txt
├── config.yaml                  # paths, split sizes, thresholds, random seed
├── docs/
│   └── DESIGN.md                # this document
├── shutter_sense/               # shared code, imported by every notebook
│   ├── data.py                  # load AVA, make the split, load my photos
│   ├── classic_features.py      # the 8 classic checks
│   ├── clip_features.py         # CLIP image + text features, cached to disk
│   ├── scorer.py                # MLP head, EMD loss, training loop
│   ├── grouping.py              # near-copy groups (cosine similarity)
│   ├── exif_reader.py           # shutter, f-number, ISO, focal length, mode
│   ├── coach.py                 # blur/exposure/noise checks + photographer rules
│   └── evaluate.py              # SRCC, top-10 overlap, pair checks
├── notebooks/
│   ├── 01_data_ava.ipynb        # download + split + look at examples
│   ├── 02_baseline.ipynb        # classic checks + ridge; CLIP text prompts
│   ├── 03_clip_scorer.ipynb     # train head; ablations; tuning
│   ├── 04_shuttersense.ipynb    # run on my Seattle photos
│   └── 05_results.ipynb         # tables + figures for slides
├── my_photos/
│   └── labels.csv               # my notes per photo (photos themselves stay on my Mac)
├── data/                        # AVA images + cached features (not committed)
└── results/                     # figures, tables, trained head weights
```

**Design rules**

- Notebooks are thin: they call functions from `shutter_sense/` and show results. The same code
  is never copied into two notebooks.
- Slow steps run once and are saved: AVA images → `data/ava/`, CLIP features →
  `data/features/*.npy`, classic features → `data/features/*.csv`. Later notebooks just load them.
- One random seed (`42`) in `config.yaml` for the split and training, so results can be repeated.
- My 61 MP photos stay on my Mac (`~/Desktop/photos`, set in `config.yaml`). Git only stores
  `labels.csv` and small result images.

```mermaid
flowchart TB
    CFG["config.yaml"] --> DATA["data.py"]
    DATA --> CLS["classic_features.py"]
    DATA --> CLIP["clip_features.py"]
    CLIP --> SC["scorer.py"]
    CLIP --> GR["grouping.py"]
    DATA --> EX["exif_reader.py"]
    CLS --> CO["coach.py"]
    EX --> CO
    SC --> EV["evaluate.py"]
    GR --> EV
    CO --> EV
```

---

## 5. Data

### 5.1 AVA (training and testing the scorer)

| Step | Detail |
|---|---|
| Source | Hugging Face copy `trojblue/AVA-Huggingface` |
| Sample | 5,000 random photos with ≥ 50 votes (seed 42) |
| Label | Vote counts for scores 1–10 → turned into shares that add up to 1 |
| Mean score | Average of the votes, e.g. 5.4 – used for ranking and the baseline |
| Split | 3,500 train · 500 validation · 1,000 test, saved as `data/split.csv` |
| Rule | The test set is used **once**, at the very end |

### 5.2 My Seattle photos (testing the coach and the picker)

Taken on the Sony α7R V, "A Day in Seattle". About 50 JPEGs: 10 comparison pairs + near-copies
of a few scenes. Each photo gets one row in `my_photos/labels.csv`:

| Column | Example | Used for |
|---|---|---|
| `filename` | `DSC01234.JPG` | link to the photo |
| `pair_id` | `P03` (blank if not in a pair) | pair tests |
| `pair_type` | `basic` / `intent` | which test |
| `changed_setting` | `shutter` / `iso` / `mode` / `focus` / `tilt` | answer key for the tip |
| `on_purpose` | `yes` / `no` | Mistake-or-Art test |
| `effect` | `silky_water`, `light_trails`, `panning`, `silhouette`, `high_key`, `bokeh` | creative tip |
| `scene` | `ferry` | answer key for near-copy groups |
| `my_top10` | `1` or blank | answer key for picking the best |

---

## 6. Methods

### 6.1 Baseline A – eight classic checks + ridge regression

Every photo is first shrunk so its long side is 640 px (the typical AVA size; AVA photos are at most
800 px). Without this, a 61 MP photo and a small AVA photo would give very different sharpness numbers
for the same amount of blur. Photos are only shrunk, never enlarged, because enlarging adds blur.

| Check | Plain-language question | How it is measured |
|---|---|---|
| Sharpness | Is it in focus? | Laplacian filter, then the spread (variance) of the result – blurry photos have weak edges and a small spread |
| Exposure | Too dark or too bright? | Brightness histogram: average brightness and % of pixels stuck at pure black or pure white |
| Contrast | Flat or punchy? | Spread of brightness values |
| Colorfulness | Lively colors? | Hasler–Süsstrunk colorfulness measure |
| Saturation | Rich colors? | Average S channel in HSV |
| Rule of thirds | Is the subject on a thirds point? | Fourier "spectral residual" saliency map → its center of mass → distance to the nearest thirds point |
| Horizon tilt | Is the horizon straight? | Canny edges → Hough lines → angle of the strongest long, nearly horizontal line |
| Clutter | Clean background? | % of pixels that are Canny edges |

The 8 checks give 10 numbers (exposure gives three: brightness, % clipped highlights, % clipped
shadows). They are standardized and fed to `Ridge` (penalty chosen on the validation set) to predict
the mean AVA score.

### 6.2 Baseline B – CLIP with no training

CLIP compares each photo with two sentences: *"a beautiful, professional photo"* and *"a bad,
amateur photo"*. Score = how much closer the photo is to the first sentence. No training at all.

### 6.3 Proposed scorer – frozen CLIP + small trained head

```mermaid
flowchart LR
    IMG["Photo"] --> PRE["Resize + center crop<br/>224 × 224"]
    PRE --> ENC["CLIP ViT-B/32<br/>image encoder<br/>(frozen)"]
    ENC --> Z["512 numbers"]
    Z --> L1["Linear 512→256<br/>ReLU, Dropout 0.2"]
    L1 --> L2["Linear 256→10<br/>Softmax"]
    L2 --> P["Share of people giving<br/>each score 1–10"]
    P --> M["Score = average<br/>e.g. 6.3"]

    style L1 fill:#fde8c8,stroke:#b5761a
    style L2 fill:#fde8c8,stroke:#b5761a
```

- Only the two highlighted layers are trained (about 134k numbers). CLIP is never changed.
- CLIP features for all 5,000 photos are computed once and cached, so each training run takes
  seconds to minutes on the Mac.
- **Loss – EMD (from NIMA).** It compares the predicted vote spread with the real one and
  punishes "far" mistakes more than "near" ones: guessing 6 when people said 7 costs less than
  guessing 2.
- **Training.** Adam, batch 64, up to 30 epochs, stop early when validation loss stops improving
  for 5 epochs; keep the best weights in `results/head_best.pt`.

### 6.4 Picking the best (near-copy grouping)

1. Take each photo's 512 CLIP numbers and scale them to length 1.
2. Two photos are near-copies if their cosine similarity is above a threshold (start at 0.90).
3. Join near-copies into groups (if A≈B and B≈C, all three are one group).
4. In each group keep the highest-scoring photo; the rest are rejected.
5. Return the top 10 kept photos.

The threshold is tuned on my own photos (0.85 → 0.95) using the `scene` column as the answer key,
because different photos of similar scenes can also look alike to CLIP.

### 6.5 Camera-settings coach

```mermaid
flowchart TD
    A["Photo"] --> B["Read EXIF<br/>shutter, f-number, ISO,<br/>focal length, mode"]
    A --> C["Measure<br/>blur · exposure · noise"]
    B --> D{"Marked<br/>on purpose?"}
    C --> D
    D -- yes --> E["Creative tip<br/>e.g. 'Nice light trails – try 2–4 s<br/>for smoother streaks'"]
    D -- no --> F{"Problem found?"}
    F -- no --> G["No tip – settings look fine"]
    F -- yes --> H["Match a rule →<br/>fix tip"]
```

**Measurements** (on the 640 px version): blur = Laplacian variance below a threshold set from
my sharp photos; exposure = % clipped highlights / shadows and mean brightness; noise =
`skimage.restoration.estimate_sigma`.

**Rules**

| Photo shows… | and the settings were… | Tip |
|---|---|---|
| Blur | Shutter slower than 1 / focal length | Use a faster shutter, or raise ISO to allow it |
| Blur | Fast shutter, wide aperture (f/2.8 or wider) | Focus was missed – focus on the subject or use f/4–f/8 |
| Blown highlights | Auto / Program mode | Use Aperture priority with −1 EV |
| Too dark | Low ISO (≤ 400) | Raise ISO, open the aperture, or add +0.7 EV |
| Grain | ISO ≥ 1600 | Lower ISO, add light, or use a tripod |
| Tilted horizon | – | Level the camera (turn on the grid / level display) |

Notes for this camera: it is full-frame, so EXIF focal length is already the "35 mm-equivalent"
needed by the hand-held rule. The α7R V has in-body stabilization, which lets you hand-hold a bit
slower than the rule says – the rule stays strict on purpose, and this is listed as a limitation.

**Mistake or Art?** The coach is run twice on the intentional shots: once with the `on_purpose`
mark (should give a creative tip) and once without it (counts how often it wrongly calls the effect
an error).

---

## 7. Notebook flow

```mermaid
flowchart LR
    N1["01_data_ava<br/>download, split"] --> N2["02_baseline<br/>classic + ridge,<br/>CLIP prompts"]
    N1 --> N3["03_clip_scorer<br/>train head,<br/>ablations"]
    N3 --> N4["04_shuttersense<br/>my photos:<br/>score, group, coach"]
    N2 --> N5["05_results<br/>tables, figures"]
    N3 --> N5
    N4 --> N5
```

| Notebook | Input | Output |
|---|---|---|
| 01 | Hugging Face AVA | `data/ava/`, `data/split.csv`, example grid |
| 02 | split + images | `classic_features.csv`, baseline SRCC (val + test) |
| 03 | split + images | `clip_features.npy`, `head_best.pt`, ablation table |
| 04 | `~/Desktop/photos` + `labels.csv` | scores, groups, tips, `results/my_photos.csv` |
| 05 | everything above | final tables and figures for the slides |

---

## 8. Evaluation

| What | Metric | Expected |
|---|---|---|
| Baseline A (classic + ridge) | SRCC with AVA mean score, test set | about 0.3–0.4 |
| Baseline B (CLIP prompts) | SRCC, test set | in between |
| CLIP + trained head | SRCC, test set (also LCC and accuracy at score 5) | about 0.55–0.65 (NIMA: ~0.61 with far more data) |
| Picking the best | How many of ShutterSense's top 10 are in my top 10 | report the count |
| Near-copy grouping | Groups match my `scene` labels | report correct / total |
| Coach, basic pairs | Tip names the setting I changed | report out of 5 |
| Mistake or Art? | Intentional shots wrongly flagged without the mark | report out of 5 |
| Mistake or Art? | Does the scorer rate the intentional shot higher than the accidental one? | report out of 5 |

**SRCC in plain words:** sort the test photos by my score and by people's score – SRCC is 1 if
the two orders match exactly and 0 if they are unrelated.

---

## 9. Ablations

| Ablation | Compare | Chosen on |
|---|---|---|
| Training | CLIP prompts (no training) vs. CLIP + head | test SRCC |
| Backbone | CLIP ViT-B/32 (512) vs. ImageNet ResNet-50 (2048; head input becomes 2048→256) | test SRCC |
| Learning rate | 0.0001 / 0.001 / 0.01 | validation SRCC |
| Dropout | 0 / 0.2 | validation SRCC |

---

## 10. Risks and fallbacks

| Risk | Fallback |
|---|---|
| AVA download is slow or some links are broken | Skip broken photos; keep sampling until 5,000 |
| Laptop too slow for 5,000 CLIP features | Run in batches and cache; it is a one-time step |
| 0.90 threshold groups different scenes together | Tune on my photos; report the chosen value |
| Blur threshold differs between AVA and my camera | Set it from my own sharp photos |
| Small test set (10 pairs) | Report counts honestly; shoot extra versions if time allows |

---

## 11. Plan

| Week | Work | Done when |
|---|---|---|
| 1 | Repo setup, notebook 01, notebook 02, fill in `labels.csv` | baseline SRCC on validation |
| 2 | Notebook 03: train head, ablations, tuning | ablation table filled |
| 3 | Notebooks 04 and 05, slides, report | results table + slides ready |
