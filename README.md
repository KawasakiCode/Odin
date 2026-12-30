# Odin — How Far Can Interpretable Facial Geometry Go?

[![CI](https://github.com/KawasakiCode/Odin/actions/workflows/ci.yml/badge.svg)](https://github.com/KawasakiCode/Odin/actions/workflows/ci.yml)

**[▶ Live demo](https://kawasakicode.github.io/Odin/)** — runs entirely in your browser
(the photo is never uploaded). No photo handy? Click one of the AI-generated sample faces.

An end-to-end ML study of **how much of a subjective human rating can be explained by
named, hand-crafted facial features — and exactly where that breaks down.** Odin
extracts 478 facial landmarks with MediaPipe, turns them into 54 interpretable
features (classical proportions, colour/texture, Procrustes shape), trains per-sex
XGBoost regressors on the SCUT-FBP5500 dataset, and benchmarks the result against
face embeddings and published deep CNNs. It ships with a React UI that explains every
prediction feature-by-feature — as a FastAPI app, and as a static site where the whole
pipeline is ported to TypeScript and verified against the Python reference.

**Stack:** Python · MediaPipe · OpenCV · scikit-learn · XGBoost · NumPy/SciPy ·
FastAPI · React + TypeScript (Vite)

> ⚠️ **This is not a tool for measuring human attractiveness.** The "score" only
> reflects the averaged opinions of the ~60 raters who labelled SCUT-FBP5500
> (predominantly East-Asian faces) — one narrow, culturally specific snapshot of
> taste, not a standard. One of the project's main findings is precisely that these
> ratings **don't transfer** to another rater population (see below). Please don't
> base your self-image on anything here.

[![Odin web demo: landmark overlay, score and per-feature contributions](docs/web_demo.png)](https://kawasakicode.github.io/Odin/)
*The live demo on an AI-generated sample face: hover any feature to see it measured on the photo.*

## Key results

| | Male R² | Female R² |
|---|---|---|
| **Odin — deployed, every feature named** | **0.647** | **0.645** |
| Odin — + unnamed PLS shape axes | 0.657 | 0.666 |
| Frozen FaceNet-512 embedding + Ridge | 0.749 | 0.759 |
| End-to-end CNN (SCUT-FBP5500 benchmark, ResNeXt-50) | ≈ 0.81 | ≈ 0.81 |

*5-fold cross-validation, 2,750 faces per sex, leakage-free (shape model refit per fold).
The deployed row includes the eyelid/brow features (finding 8); the unnamed-axes row
was measured before they were added, on the earlier 51 features.*

- **Interpretable features hit a ceiling at ~0.63–0.66 R²**, and the *features* set it,
  not the model — bigger models and tuning never moved it. I measured the gap to the
  deep-learning ceiling instead of guessing it.
- **I deliberately gave up ~0.03 R²** to keep the model fully explainable: the extra
  lift came from shape axes that ablations showed were diffuse and un-nameable.
- **The labels are population-specific.** Trained on SCUT, the model ranks held-out
  SCUT males at Spearman ≈ 0.76 but a different population's males (Chicago Face
  Database) at **≈ 0.04 — essentially random**; females transfer moderately (≈ 0.35).
- **Every prediction is explainable.** Per-feature contributions (XGBoost TreeSHAP)
  sum exactly to the score, and the UI highlights the landmarks behind each ratio.

![Ceiling comparison](plots/1_ceiling_comparison.png)

## Quickstart

Requires **Python 3.10+** (and **Node.js** for the web UI).

```bash
pip install -r requirements.txt
```

Download the MediaPipe face landmarker into `models/`:
<https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task>

**CLI:**
```bash
python -m Odin.main path/to/photo.jpg --sex male
# → Attractiveness (MALE): 7.64 / 10
#   Contributions per feature: {...}
```

**Web UI** — upload a photo and get the landmark overlay, every ratio (hover one to
highlight the landmarks it uses, with the male/female reference value beside it),
the per-feature contributions, and the score:
```bash
# backend (same Python env as the CLI)
pip install -r odin_ui/backend/requirements.txt
cd odin_ui/backend && uvicorn app:app --reload --port 8000

# frontend (new terminal)
cd odin_ui/frontend && npm install && npm run dev   # → http://localhost:5173
```
If the SCUT benchmark CNN weights are present in `pretrained_models/` (see
[Benchmark CNNs](#behaviour-vs-the-benchmark-cnns-out-of-distribution)), the UI shows
their scores next to Odin's; otherwise that panel is skipped.

## How it works

```
photo ──► MediaPipe FaceLandmarker (478 3-D landmarks) + hairline (trichion) detection
      ──► geometric ratios   (thirds, fifths, golden ratio, FWHR, jaw angles, eye aspect, …)
      ──► appearance         (skin texture, colour-unevenness, blemishes, lip/eye/skin colour, CIELab contrasts)
      ──► Procrustes shape   (averageness + ~7 named PLS shape axes per sex)
      ──► XGBoost regressor  ──► 1–10 score + per-feature contributions
```

Engineering details that mattered:

- **Train/inference parity.** Every feature is computed on pixel-space landmarks by
  the same code at training and inference time (ratios coincide with normalised
  coordinates only on square images like SCUT's). Each model is bundled with its
  feature order and fitted shape basis, so inference reproduces the exact vector.
- **Leakage-free evaluation.** The supervised shape model (PLS) is refit inside every
  CV fold; headline numbers are out-of-fold, and the ablations below are averaged
  over 10 seeds with paired comparisons.
- **Interpretability as a constraint, not an afterthought.** Every feature in the
  deployed model has a name; the shape axes kept are those that map to a describable
  deformation (e.g. *jaw angularity × face width-to-height*, the single top male
  feature).

## Web version

The [live demo](https://kawasakicode.github.io/Odin/) runs the entire pipeline in the
browser, so it's a static site and the photo never leaves the device. MediaPipe runs as
WASM, and the feature code, Procrustes/PLS shape model, XGBoost inference and TreeSHAP
contributions are ported to TypeScript ([`odin_web/`](odin_web/)). A port is only useful
if it reproduces the numbers the model was trained on, so it is tested stage by stage
against the Python reference: on 36 held-out faces every feature, score and contribution
matches to within 1e-6, and browser MediaPipe lands within ~0.001 px of Python's
landmarks. Getting there meant reimplementing OpenCV's 8-bit Lab/grayscale conversions
bit-exactly and its polygon rasterisation pixel-exactly. The site also checks head pose
and expression against the range of the training photos and warns when a photo falls
outside it (e.g. a head turned 16°), since the ratios assume a frontal, neutral face.
Details: [odin_web/README.md](odin_web/README.md).

## Findings in detail

**1. Model choice matters in a teachable way.** RandomForest, as a leaf-averaging
model, regresses the tails toward the mean — it literally can't rate an 8/10 face as
an 8. XGBoost's boosting follows the full curve, so RandomForest was dropped. Even
so, hand-crafted features compress the extremes:

![Predicted vs actual](plots/2_predicted_vs_actual.png)

**2. Supervised shape (PLS) is the biggest lever — but it resists naming.** Replacing
unsupervised shape-PCA with PLS (axes oriented toward the rating, not raw variance)
roughly doubles what shape contributes: averageness + 25 PLS axes add **+0.044
(female) / +0.065 (male) R²** over the ratios alone (10-seed out-of-fold; the sign
never flips), with ~0.03 of that being PLS beating PCA at equal axis count. But
leave-one-out said every axis was individually droppable, while dropping them as a
batch cost real R² — the lift is spread across many correlated axes that don't map to
nameable deformations. So the deployed model keeps only the ~7 named axes per sex.
PLS also closed the old gap between the sexes: male geometry, which had trailed
under PCA, now matches female.

![Procrustes ΔR²](plots/5_procrustes_delta.png)

**3. Hand-crafted skin descriptors barely move the needle.** To test whether the gap
to deep models is nameable skin texture waiting to be measured, I added
colour-unevenness (CIELab a\*/b\* spread) and a band-pass blemish detector. They add
only **+0.006 (female) / +0.005 (male) R²** — real (the sign holds) but negligible.
The remaining gap is holistic gestalt and photographic confounds, not features I
forgot to engineer.

**4. A generic embedding already holds most of the signal.** A *frozen* face-
recognition embedding (FaceNet-512) with a linear model reaches ~0.75 R² — about 94%
of the fine-tuned CNN ceiling. Most of the extractable signal lives in a generic face
representation, not in attractiveness-specific training.

**5. What the model leans on.** Geometry dominates, with Procrustes shape and
colour/texture contributing:

![Feature importance](plots/3_feature_importance.png)

**6. The bias finding: male ratings don't transfer across rater populations.**

![Cross-population transfer](plots/4_cross_population_transfer.png)

The data — SCUT-FBP5500 label distribution, 2,750 faces per sex, each averaged over
~60 raters:

![Label distribution](plots/6_label_distribution.png)

All plots are aggregate statistics (no face images), reproducible with
`python plots/generate_plots.py` (needs the training cache, see below).

**7. What each feature explains by itself.** Each feature below was given its own
model with no other features (XGBoost, `train.py`'s settings), and scored by how
much of the rating variance it predicts on held-out faces (5-fold OOF R², 10
seeds; the SD across seeds is ≤ 0.006 for every feature, so a gap of 0.01 is
real). *r* is the plain correlation with the rating, for the direction: negative
means lower values go with higher ratings. Shape axes are learned per sex, so the
two columns are separate rankings. Values below 0 (no better than guessing the
average) are shown as 0. Reproduce with `run_solo_r2()` in
`odin_training/procrustes_features.py`.

Solo R² is not importance inside the full model: correlated features share
signal, so a feature can explain a lot alone and add little on top of the rest
(and vice versa). ★ = the three eyelid/brow features from finding 8, added to
the shipped model. *Facial symmetry* is a deviation score (lower =
more symmetric), so its positive r means faces scored as slightly *less*
symmetric were rated higher in SCUT; I haven't investigated why.

| # | Female feature | R² alone | r | Male feature | R² alone | r |
|---|---|---|---|---|---|---|
| 1 | Jaw slope (°) | 0.288 | +0.54 | Shape axis: Jaw angularity & face width-to-height | 0.309 | -0.55 |
| 2 | Shape axis: Lower-face length | 0.268 | -0.52 | Jaw slope (°) | 0.286 | +0.53 |
| 3 | Jaw contour deviation (°) | 0.214 | -0.47 | Lower / upper lip | 0.156 | +0.31 |
| 4 | Cheekbone / jaw taper | 0.196 | +0.46 | Facial fifths | 0.152 | -0.41 |
| 5 | Facial fifths | 0.188 | -0.45 | Lid-to-brow height ★ | 0.143 | -0.40 |
| 6 | Lower third % | 0.146 | -0.40 | Inter-eye / eye width | 0.142 | -0.38 |
| 7 | Lower / upper lip | 0.115 | +0.24 | Upper lid-to-brow gap ★ | 0.128 | -0.35 |
| 8 | Face height / jaw width | 0.114 | +0.32 | Jaw contour deviation (°) | 0.107 | -0.35 |
| 9 | Shape axis: Nose–mouth spacing & lip fullness | 0.113 | +0.24 | Cheekbone / jaw taper | 0.102 | +0.34 |
| 10 | Shape axis: Eye spacing & face width | 0.104 | +0.35 | Canthus–alare slope (°) | 0.089 | +0.32 |
| 11 | Inter-eye / eye width | 0.095 | -0.32 | Facial width-to-height | 0.080 | -0.29 |
| 12 | Upper third % | 0.082 | +0.24 | Eye aspect ratio (openness) | 0.077 | +0.31 |
| 13 | Eye aspect ratio (openness) | 0.080 | +0.30 | Shape axis: Chin–mouth (lower-third) balance | 0.077 | +0.23 |
| 14 | Lip–skin redness contrast | 0.077 | +0.30 | Shape axis: Nose size & midface proportion | 0.069 | +0.29 |
| 15 | Facial width-to-height | 0.075 | -0.28 | Lower third % | 0.050 | -0.25 |
| 16 | Skin colour (green) | 0.070 | +0.27 | Face height / jaw width | 0.047 | +0.20 |
| 17 | Stomion–menton / canthus | 0.070 | -0.27 | Facial symmetry (lower = better) | 0.042 | +0.23 |
| 18 | Eye–skin luminance contrast | 0.062 | +0.26 | Upper third % | 0.040 | +0.09 |
| 19 | Canthal tilt (°) | 0.061 | +0.28 | Stomion–menton / canthus | 0.040 | -0.22 |
| 20 | Facial contrast (avg) | 0.056 | +0.25 | Skin tone unevenness | 0.037 | +0.21 |
| 21 | Face height / width (golden) | 0.056 | +0.22 | Canthal tilt (°) | 0.035 | +0.22 |
| 22 | Eye spacing / cheekbone (46% ideal) | 0.054 | +0.26 | Lower third — lower % | 0.035 | +0.21 |
| 23 | Shape axis: Jaw slope & asymmetry | 0.048 | +0.23 | Lower third — upper % | 0.034 | -0.21 |
| 24 | Lid-to-brow height ★ | 0.048 | -0.25 | Skin texture (Laplacian var.) | 0.031 | -0.01 |
| 25 | Lip colour (red) | 0.039 | +0.22 | Eye asymmetry | 0.026 | +0.19 |
| 26 | Skin colour (red) | 0.035 | +0.21 | Facial contrast (avg) | 0.025 | +0.17 |
| 27 | Skin colour (blue) | 0.033 | +0.19 | Shape typicality (averageness) | 0.025 | +0.19 |
| 28 | Eye asymmetry | 0.032 | +0.22 | Eye–skin luminance contrast | 0.024 | +0.17 |
| 29 | Upper lid-to-brow gap ★ | 0.022 | -0.18 | Eye spacing / cheekbone (46% ideal) | 0.024 | +0.13 |
| 30 | Canthus–alare slope (°) | 0.021 | +0.16 | Eye colour (red) | 0.023 | -0.18 |
| 31 | Lower third — lower % | 0.019 | +0.18 | Shape axis: Cheekbone-to-jaw width | 0.023 | +0.17 |
| 32 | Lower third — upper % | 0.018 | -0.18 | Midface height (36% ideal) | 0.021 | +0.18 |
| 33 | Skin redness unevenness | 0.017 | +0.15 | Face height / width (golden) | 0.021 | +0.12 |
| 34 | Lip–skin luminance contrast | 0.016 | +0.15 | Nose width / eye spacing | 0.014 | +0.12 |
| 35 | Lip colour (green) | 0.015 | +0.12 | Skin redness unevenness | 0.008 | +0.13 |
| 36 | Middle third % | 0.011 | +0.06 | Shape axis: Facial asymmetry | 0.007 | +0.13 |
| 37 | Midface height (36% ideal) | 0.011 | -0.01 | Brow-to-eyelid ratio ★ | 0.006 | -0.09 |
| 38 | Skin tone unevenness | 0.011 | +0.15 | Lip–skin luminance contrast | 0.006 | +0.12 |
| 39 | Mouth / nose width | 0.008 | +0.05 | Skin colour (green) | 0.004 | +0.10 |
| 40 | Shape axis: Lower-third balance | 0.008 | -0.13 | Middle third % | 0.001 | +0.11 |
| 41 | Shape axis: Face width & nose proportion | 0.007 | +0.13 | Shape axis: Face width & jaw contour | 0.001 | +0.10 |
| 42 | Facial symmetry (lower = better) | 0.007 | +0.12 | Lip–skin redness contrast | 0.001 | +0.09 |
| 43 | Skin texture (Laplacian var.) | 0.004 | +0.03 | Nose width / face | 0.000 | -0.03 |
| 44 | Nose width / eye spacing | 0.003 | -0.06 | Lip colour (red) | 0.000 | -0.03 |
| 45 | Shape typicality (averageness) | 0.003 | +0.06 | Lip colour (blue) | 0.000 | -0.02 |
| 46 | Skin blemish / spot level | 0.003 | +0.11 | Mouth / nose width | 0.000 | +0.05 |
| 47 | Shape axis: Chin height & width-to-height | 0.002 | -0.09 | Eye colour (green) | 0.000 | -0.06 |
| 48 | Eye–skin redness contrast | 0.002 | -0.09 | Skin colour (blue) | 0.000 | +0.02 |
| 49 | Eye colour (red) | 0.002 | -0.06 | Eye–skin redness contrast | 0.000 | -0.03 |
| 50 | Lip colour (blue) | 0.001 | +0.09 | Shape axis: Eye spacing & fifths | 0.000 | -0.07 |
| 51 | Eye colour (green) | 0.000 | +0.04 | Skin colour (red) | 0.000 | +0.00 |
| 52 | Eye colour (blue) | 0.000 | +0.03 | Skin blemish / spot level | 0.000 | +0.02 |
| 53 | Brow-to-eyelid ratio ★ | 0.000 | +0.07 | Lip colour (green) | 0.000 | +0.02 |
| 54 | Nose width / face | 0.000 | -0.05 | Eye colour (blue) | 0.000 | -0.04 |

**8. Lid-to-brow height and the upper lid-to-brow gap.** Three features, now in the shipped
model, from
MediaPipe landmarks 159→27 / 386→257 (lash line → the mesh point above it,
*lid-to-brow height*) and 27→223 / 257→443 (that point → just below the brow,
*upper lid-to-brow gap*), each averaged over both eyes and divided by the
interpupillary distance, plus their ratio. Added to the previous 51 features, all
three together raise CV R² by **+0.006 ± 0.003 (female) and +0.010 ± 0.005
(male)**, better in 10/10 seeds for both. Alone, the three explain 6% (female) and
19% (male) of the variance. A lower lid-to-brow height (the brow sitting closer to
the lash line) goes with higher ratings in both sexes (r = −0.25 / −0.40), inside
both the Asian and the Caucasian faces. Reproduce with `run_eyelid_brow_test()`.

The first feature was designed as *upper eyelid exposure*, but it doesn't measure
visible lid. MediaPipe has no eyelid-fold point: 27 / 257 are placed in proportion
to the lash line and the brow, so the distance tracks how high the brow sits. On
hooded eyes the two disagree (lots of lid-to-brow height, almost no visible lid).
A pixel-based fold detector (walking up from the lash line and taking the darkest
dip in brightness before the brow, like the hairline detector) found that true
visible-lid exposure has **no detectable link** to the ratings (r = −0.02 female /
−0.03 male) and adds nothing to the model, while its fold-to-brow distance
repeated the brow-height signal (r = −0.19 / −0.33). With SCUT's 350 px photos it
resolved a fold in both eyes for only 10% of faces, so a subtle effect of visible
lid could still hide in the noise. The detector was not kept.

Lid-to-brow height and the upper gap can't be separated freely: in
MediaPipe's mesh the lid-to-brow region scales as one unit, so the two distances
are correlated at r = 0.91 (female) / 0.92 (male), and every brow landmark tried
(223, 52, pupil-to-brow height) tracks the height at r ≥ 0.80. A large height with
a short upper gap almost never occurs in absolute terms (≤ 5 faces of 2,750).
So the grid below splits faces into lid-to-brow height tertiles, then splits each
tertile by the upper gap *relative to that height*. Values are rating points vs.
the sex's average: **adj.** = mean rating of the ~305 faces in the cell, corrected
for ethnicity (rating minus its Asian/Caucasian group mean); **model** = what the
full model (+ the three features) predicts when only these two are moved to the
cell's values for every face, relative to mid/mid. Reproduce with
`run_eyelid_brow_grid()`.

| Lid-to-brow height | Upper gap (for that height) | Female adj. | Female model | Male adj. | Male model |
|---|---|---|---|---|---|
| low | low | +0.22 | −0.08 | +0.38 | −0.34 |
| low | mid | +0.34 | +0.00 | +0.73 | −0.04 |
| low | high | +0.53 | +0.04 | +0.65 | +0.07 |
| mid | low | −0.01 | −0.07 | +0.06 | −0.13 |
| mid | mid | +0.20 | 0.00 | +0.23 | 0.00 |
| mid | high | +0.09 | −0.00 | −0.19 | −0.01 |
| high | low | −0.40 | −0.17 | −0.45 | −0.31 |
| high | mid | −0.34 | −0.13 | −0.58 | −0.20 |
| high | high | −0.61 | −0.17 | −0.83 | −0.21 |

Lid-to-brow height carries the weight: going from low to high costs about 0.6–1.1
(female) and 0.8–1.5 (male) points in the raw data. The upper gap on top of that
is a smaller, sex-specific effect. A linear model with an ethnicity control
agrees: per standard deviation, the height costs −0.81 (female) / −0.61 (male)
points (p < 10⁻¹⁷). At the same height, a larger upper gap *adds* +0.47 for
women (p ≈ 10⁻⁹), with a small negative interaction (−0.07, p < 0.001: it helps
less when the height is large). For men, the gap adds nothing beyond the
height (−0.08, p = 0.31). The model's own effects are much smaller than the raw
differences because other features (eye openness, eye spacing, shape axes)
already carry most of the same information. In the raw data, a short upper
gap for its height is never the best cell except for men with a large
height, where it is the least bad (−0.45 vs. −0.83 for a long one).

## Model performance

Per-sex models, 54 features, 5-fold CV, labels on a 1–10 scale (rescaled from SCUT's
1–5):

| Model | MAE | RMSE | R² |
|-------|-----|------|-----|
| Female | 0.737 | 0.956 | 0.645 ± 0.019 |
| Male (raw XGBoost) | 0.647 | 0.866 | 0.647 ± 0.022 |

To compare with the deep-CNN SCUT literature (≈ 0.21 MAE on 1–5), divide MAE by
2.25. The CNN reference is the official SCUT-FBP5500 benchmark (Liang et al., 2018):
ResNeXt-50 reports Pearson ≈ 0.90 (≈ 0.81 R²) under 5-fold CV, trained on all 5,500
faces pooled rather than per sex — so treat it as a ceiling reference, not a
like-for-like number.

A male-only **presentation boost** (`male_boost`) can stretch above-mean scores toward
a more intuitive scale. It intentionally trades fit against SCUT's raters, so it is a
display choice, not an accuracy improvement.

## Behaviour vs. the benchmark CNNs (out-of-distribution)

As a sanity check on unseen faces, I scored 60 faces — 10 attractive / 10 average /
10 unattractive per sex, from the Chicago Face Database (average/unattractive) and
web photos (attractive) — with Odin (raw, no boost) and the three published SCUT
benchmark CNNs (AlexNet, ResNet-18, ResNeXt-50), run through OpenCV's Caffe importer
(`benchmark_faces.py`, `pretrained_models/cnn_scorer.py`).

- **All four models rank the tiers correctly** (attractive > average > unattractive,
  both sexes).
- **Odin separates the tiers more** (+2.50 between attractive and unattractive means
  vs. +1.78–1.89 for the CNNs; std 1.34 vs ~1.0). The CNNs compress toward the middle
  on unfamiliar faces.
- **But Odin is systematically harsher at the bottom** (floor 2.6 vs. 3.8–4.5), and
  without ground-truth ratings there's no way to say whether that's right — it may
  simply be over-harsh.

Caveats: n = 10 per tier, the tiers are my own binning, and image size correlates with
score (r ≈ −0.7 for *every* model) because the attractive set were small web images —
an unavoidable confound in this test set. Suggestive behaviour, not a benchmark.

The CNN weights are third-party and not redistributed here; to reproduce, place the
`*.caffemodel` / `*_deploy.prototxt` files from the
[SCUT-FBP5500 release](https://github.com/HCIILAB/SCUT-FBP5500-Database-Release) in
`pretrained_models/`.

## Project structure

```
Odin/                          # inference pipeline: image → features → score
├── main.py                    #   CLI, build_features(), contributions, male_boost()
└── Face_analysis/
    ├── landmarks.py           #   MediaPipe Tasks landmark extraction
    ├── face_data.py           #   478 raw points → named semantic points
    ├── trichion.py            #   hairline detection (replaces MediaPipe's estimate)
    ├── constants.py           #   config, feature/boost constants
    ├── utils.py               #   angle helpers
    └── Ratios/
        ├── calculate_ratios.py    # classical geometric ratios
        ├── appearance.py          # colour / texture / CIELab contrast / blemish
        ├── regions.py             # sampling polygons (lips/eyes/cheeks/forehead)
        └── shape.py               # Procrustes alignment + shape features
odin_training/                 # training side (datasets NOT included — see below)
├── data_scut.py               #   SCUT feature extraction → CSV cache
├── extract_landmarks.py       #   one-time raw-landmark cache (for shape features)
├── shape_utils.py             #   generalised Procrustes + shape-PLS fitting
├── procrustes_features.py     #   shape-feature experiments and ablations
├── train.py                   #   XGBoost training, CV, bundle export
└── overlay.py                 #   debug region overlays
odin_ui/                       # web UI
├── backend/app.py             #   FastAPI wrapper around the exact Odin pipeline
└── frontend/                  #   Vite + React + TypeScript
odin_web/                      # static in-browser build (GitHub Pages)
├── src/core/                  #   TypeScript port of the pipeline + XGBoost/TreeSHAP
├── export_model.py            #   joblib bundles → JSON for the browser
├── parity/                    #   stage-by-stage parity tests against Python
└── tests/                     #   TypeScript unit tests
tests/                         # Python tests (pytest)
.github/workflows/ci.yml       # runs both test suites + browser parity on every push
facenet_cnn/                   # FaceNet-512 embedding + Ridge ceiling experiment
pretrained_models/cnn_scorer.py  # runs the SCUT benchmark CNNs via OpenCV DNN
benchmark_faces.py             # out-of-distribution comparison vs. the CNNs
plots/generate_plots.py        # all README figures
models/                        # trained per-sex XGBoost bundles (.joblib)
```

## Tests

Every push runs both pipelines in [GitHub Actions](.github/workflows/ci.yml) on a
set of reference faces that can be committed: the public-domain AI sample faces plus
mirrored, rotated, resized and cropped-by-the-frame variants (the SCUT images can't
be redistributed).

- **Python** (`pytest`): every feature, score and contribution reproduces the
  recorded values; end to end, MediaPipe lands within 0.05 px of the recorded
  landmarks; ratios and shape features are invariant to translation/scale/rotation
  as designed; the male boost is monotone and capped; and the browser's exported
  models are in sync with the `.joblib` bundles.
- **TypeScript** (`npm test` in `odin_web/`): the OpenCV reimplementations against
  `cv2` reference outputs (colour conversion, polygon fills incl. off-image ones), TreeSHAP
  against brute-force Shapley values on random trees, the same invariances, and the
  head-pose maths.
- **Parity**: the TypeScript pipeline against Python on every reference face (within
  1e-6), browser MediaPipe against Python MediaPipe in headless Chrome, and a smoke
  test that clicks a sample face on the built site.

```bash
pip install -r requirements-dev.txt && pytest
cd odin_web && npm test && npm run parity -- parity/fixtures_ci
```

## Reproducing the training

Training needs the SCUT-FBP5500 dataset (not included) placed under
`odin_training/scut/` (`Images/` and `All_Ratings.xlsx`), plus `openpyxl`,
`matplotlib` and `seaborn`.

```bash
cd odin_training
python extract_landmarks.py   # one-time raw-landmark cache
python data_scut.py           # feature extraction → training_data_scut.csv
python train.py               # CV report + 54-feature bundles in models/
```

The FaceNet ceiling experiment (`facenet_cnn/`) additionally needs `deepface`.

## Using the model in another project

A `.joblib` bundle is **not** self-contained: a prediction is only valid if the input
features come from this exact pipeline (same landmarks, pixel scaling, hairline
detection, ratio definitions, shape basis and column order). Copy `Odin/` and
`models/` together.

Each bundle is a dict: `xgboost`, `feature_names` (required column order), `label`,
`target`, `n_samples`, male calibration stats `xgb_pred_mean` / `xgb_pred_max`, and the
shape model `shape_ref_mean` / `shape_pls` (a fitted `PLSRegression`). The shape step
computes all 25 PLS axes; unnamed ones are dropped by reindexing on `feature_names`.

```python
import joblib, pandas as pd
from Odin.Face_analysis.landmarks import calculate_landmarks_array
from Odin.Face_analysis.face_data import extract_face_data
from Odin.Face_analysis.trichion import apply_trichion
from Odin.Face_analysis.Ratios.appearance import appearance_features
from Odin.main import build_features, add_shape_features, male_boost

landmarks, img = calculate_landmarks_array("photo.jpg")
h, w = img.shape[:2]
px = landmarks.copy(); px[:, 0] *= w; px[:, 1] *= h; px[:, 2] *= w  # pixel space

face_data = extract_face_data(px)
appearance = appearance_features(img, px)
apply_trichion(face_data, img)                        # detected hairline, as in training

model = joblib.load("models/model_male.joblib")
features = build_features(face_data, appearance)
add_shape_features(features, px, model)               # Procrustes features
X = pd.DataFrame([features], columns=model["feature_names"])

score = float(model["xgboost"].predict(X)[0])
if model["label"] == "MALE":                          # optional presentation boost
    score = male_boost(score, model)
print(round(score, 2))
```

## Data & ethics

The SCUT-FBP5500 dataset and the Chicago Face Database (used only for the
cross-population analysis) are **not included** — they are photographs of real people
under academic-use terms, and redistributing them would be a licensing and privacy
violation. Only code, aggregate plots and the trained models are published. The
ratings are subjective judgments from a specific, non-representative rater pool, and
the transfer result above shows how little they generalise — treat every number here
as a property of that dataset, not of faces.

## Dataset citations

If you retrain or build on this work, cite the original datasets.

**SCUT-FBP5500** — primary training data:

> Liang, L., Lin, L., Jin, L., Xie, D., & Li, M. (2018). SCUT-FBP5500: A Diverse
> Benchmark Dataset for Multi-Paradigm Facial Beauty Prediction. *2018 24th
> International Conference on Pattern Recognition (ICPR)*, 1598–1603.
> https://doi.org/10.1109/ICPR.2018.8546038

```bibtex
@inproceedings{liang2018scutfbp5500,
  title        = {{SCUT-FBP5500}: A Diverse Benchmark Dataset for Multi-Paradigm Facial Beauty Prediction},
  author       = {Liang, Lingyu and Lin, Luojun and Jin, Lianwen and Xie, Duorui and Li, Mengru},
  booktitle    = {2018 24th International Conference on Pattern Recognition (ICPR)},
  pages        = {1598--1603},
  year         = {2018},
  organization = {IEEE},
  doi          = {10.1109/ICPR.2018.8546038}
}
```

**Chicago Face Database (CFD)** — cross-population transfer analysis only (not
shipped, not used to train the models). Per the CFD usage terms:

> CFD: Ma, D. S., Correll, J., & Wittenbrink, B. (2015). The Chicago Face Database:
> A Free Stimulus Set of Faces and Norming Data. *Behavior Research Methods, 47*,
> 1122–1135. https://doi.org/10.3758/s13428-014-0532-5
>
> CFD-INDIA: Lakshmi, A., Wittenbrink, B., Correll, J., & Ma, D. S. (2021). The
> India Face Set: International and Cultural Boundaries Impact Face Impressions and
> Perceptions of Category Membership. *Frontiers in Psychology, 12*, 627678.
> https://doi.org/10.3389/fpsyg.2021.627678
>
> CFD-MR (if you use the multiracial expansion): Ma, D. S., Kantner, J., &
> Wittenbrink, B. (2021). Chicago Face Database: Multiracial Expansion. *Behavior
> Research Methods, 53*, 1289–1300. https://doi.org/10.3758/s13428-020-01482-5

## License

Code is released under the Apache 2.0 license (see `LICENSE` and `NOTICE`). The
ratios themselves come from public facial-aesthetics literature and are not owned by
this project.
