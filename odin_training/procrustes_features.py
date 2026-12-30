"""
Procrustes/shape features experiment.

Adds two kinds of holistic geometry features the 40 hand-crafted ratios miss:
  - averageness: Procrustes distance of a face's shape to the consensus (mean)
    shape — a classic, strong attractiveness predictor.
  - shape-PCA: top-K principal components of the Procrustes-aligned landmark
    configuration — the "gestalt of geometry" (how everything sits together).

Reports honest 5-fold CV R²/MAE for XGB on the 40 ratios vs 40 + shape features.
The mean shape (for averageness) and the PCA basis are fit on each fold's TRAIN
split only, so the comparison isn't leaky.
"""
import sys
from pathlib import Path

# Project root = the directory that contains the `Odin` package (one level up
# from this file). Ensure it is importable before any `from Odin...` import.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATHS = {
    "male": PROJECT_ROOT / "models" / "model_male.joblib",
    "female": PROJECT_ROOT / "models" / "model_female.joblib",
}

# Force strictly single-threaded execution. These cap the BLAS/OpenMP pools that
# numpy/scipy/sklearn use for the SVDs in GPA and PCA, and MUST be set before
# numpy is imported. XGBoost is pinned separately via n_jobs=1. Slower, but never
# oversubscribes the machine.
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
import joblib
from shape_utils import load_landmarks
from Odin.Face_analysis.Ratios.shape import align_to_reference
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm
import xgboost as xgb

N_PCA = 15
RS = [42, 45, 33, 12, 63, 67, 83, 23, 98, 10]

# The colour-unevenness / spot descriptors whose marginal value we test.
SKIN_FEATURES = ["skin_a_std", "skin_b_std", "skin_spot_burden"]


def center_scale(X):
    """Center each config at its centroid and scale to unit centroid size."""
    X = X - X.mean(axis=1, keepdims=True)
    size = np.sqrt((X ** 2).sum(axis=(1, 2), keepdims=True))
    return X / size


def gpa(X, iters=4):
    """Generalized Procrustes alignment. X: (n, p, 2) -> aligned (n, p, 2)."""
    Xc = center_scale(X.astype(np.float64))
    mean = Xc[0].copy()
    for _ in range(iters):
        for i in range(len(Xc)):
            R, _ = orthogonal_procrustes(Xc[i], mean)
            Xc[i] = Xc[i] @ R
        mean = Xc.mean(axis=0)
        mean /= np.sqrt((mean ** 2).sum())
    return Xc  # aligned configs (rotations to a stable consensus)


def xgb_oof(X, y, rs):
    """5-fold OOF predictions with early stopping (matches train.py)."""
    oof = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=rs).split(X):
        Xtr, ytr = X[tr], y[tr]
        Xt, Xv, yt, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=rs)
        m = xgb.XGBRegressor(n_estimators= 1000, learning_rate=0.05, max_depth=4,
                             subsample=0.8, colsample_bytree=0.7, reg_lambda=2,
                             early_stopping_rounds=50, random_state = rs)
        m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
        oof[te] = m.predict(X[te])
    return oof

def _fit_xgb(Xtr, ytr, Xte, rs):
    """Fit one XGB (train.py params, early stopping) and predict Xte."""
    Xt, Xv, yt, yv = train_test_split(Xtr, ytr, test_size=0.2, random_state=rs)
    # Strictly single-threaded (n_jobs=1) so it never oversubscribes the machine
    # (train.py's own params are otherwise matched).
    m = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                         subsample=0.8, colsample_bytree=0.7, reg_lambda=2,
                         early_stopping_rounds=50, random_state=rs, n_jobs=1)
    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
    return m.predict(Xte)


def run_skin_dr2():
    """
    Marginal ΔR² of the skin colour-unevenness / spot features.

    For each of the RS seeds, two full models (ratios + averageness + shape-PCA)
    are trained with 5-fold OOF — one WITH the three skin features, one WITHOUT —
    sharing the same folds and the same per-fold shape model, so the only
    difference is those three columns. Reports mean ± std (ddof=1, sample) of the
    paired ΔR² over the 10 seeds, per sex.
    """
    # Read each archive member ONCE — npz[...] is a lazy loader that re-reads and
    # re-decompresses the whole array on every access, so indexing it inside the
    # loop would reload ~40 MB per iteration and blow up memory.
    npz = np.load("landmarks_scut.npz", allow_pickle=True)
    ids = npz["ids"]
    lm = npz["landmarks"]  # (N, 478, 2), loaded once
    id2lm = {i: lm[k] for k, i in tqdm(enumerate(ids), total=len(ids),
                                       desc="index landmarks")}

    df = pd.read_csv("training_data_scut.csv")
    df = df[df["Image_ID"].isin(id2lm)].reset_index(drop=True)
    df["sex"] = df["Image_ID"].str[1]

    fn_all = [c for c in df.columns if c not in ("Image_ID", "Attractiveness", "sex")]
    fn_no = [c for c in fn_all if c not in SKIN_FEATURES]
    missing = [c for c in SKIN_FEATURES if c not in fn_all]
    if missing:
        raise SystemExit(f"CSV is missing {missing} — delete/regenerate "
                         "training_data_scut.csv so the skin features are present.")

    # Precompute per sex once (GPA alignment is label-free, seed-independent).
    data = {}
    for sex, name in tqdm([("F", "FEMALE"), ("M", "MALE")],
                          desc="GPA align per sex"):
        sub = df[df["sex"] == sex].reset_index(drop=True)
        raw = np.stack([id2lm[i] for i in sub["Image_ID"]])
        data[name] = dict(
            y=sub["Attractiveness"].values,
            Xall=sub[fn_all].fillna(sub[fn_all].mean()).values,
            Xno=sub[fn_no].fillna(sub[fn_no].mean()).values,
            aligned=gpa(raw).reshape(len(sub), -1),
        )

    withs = {"FEMALE": [], "MALE": []}
    withouts = {"FEMALE": [], "MALE": []}
    deltas = {"FEMALE": [], "MALE": []}

    for rs in tqdm(RS, desc="seeds"):
        for name in tqdm(("FEMALE", "MALE"), desc=f"seed {rs}", leave=False):
            d = data[name]
            y, aligned = d["y"], d["aligned"]
            oof_w, oof_n = np.zeros(len(y)), np.zeros(len(y))
            for tr, te in tqdm(KFold(5, shuffle=True, random_state=rs).split(np.arange(len(y))),
                               total=5, desc=f"{name} folds", leave=False):
                mean_tr = aligned[tr].mean(axis=0)
                pca = PCA(n_components=N_PCA, random_state=rs).fit(aligned[tr])

                def aug(X, idx):
                    avg = np.linalg.norm(aligned[idx] - mean_tr, axis=1, keepdims=True)
                    return np.hstack([X[idx], avg, pca.transform(aligned[idx])])

                oof_w[te] = _fit_xgb(aug(d["Xall"], tr), y[tr], aug(d["Xall"], te), rs)
                oof_n[te] = _fit_xgb(aug(d["Xno"], tr), y[tr], aug(d["Xno"], te), rs)

            r2w, r2n = r2_score(y, oof_w), r2_score(y, oof_n)
            withs[name].append(r2w)
            withouts[name].append(r2n)
            deltas[name].append(r2w - r2n)
        print(f"  seed {rs}: "
              f"F Δ={deltas['FEMALE'][-1]:+.4f}  M Δ={deltas['MALE'][-1]:+.4f}")

    for name in ("FEMALE", "MALE"):
        w, n, dl = (np.array(withs[name]), np.array(withouts[name]),
                    np.array(deltas[name]))
        print(f"\n=== {name}: skin-feature ΔR² over {len(RS)} seeds ===")
        print(f"  without skin : R2 = {n.mean():.3f} ± {n.std(ddof=1):.3f}")
        print(f"  with skin    : R2 = {w.mean():.3f} ± {w.std(ddof=1):.3f}")
        print(f"  ΔR²          : {dl.mean():+.4f} ± {dl.std(ddof=1):.4f}")


def run_shape_compare(k_pca=15, k_pls=15, seeds=RS):
    """
    PCA vs PLS shape projection, honest 10-seed 5-fold OOF, per sex.

    Three models are compared: ratios only, ratios + PCA-shape, ratios + PLS-shape
    (both projections carry the same averageness feature, so the only difference is
    HOW the shape axes are chosen). Both the PCA and the PLS basis are refit on each
    fold's TRAIN split — mandatory for PLS, which sees y — so nothing leaks. Prints
    mean ± std (ddof=1) R² and the paired PLS − PCA gap. Pass seeds=[42] for a quick
    single-seed smoke test.
    """
    npz = np.load("landmarks_scut.npz", allow_pickle=True)
    ids, lm = npz["ids"], npz["landmarks"]
    id2lm = {i: lm[k] for k, i in enumerate(ids)}

    df = pd.read_csv("training_data_scut.csv")
    df = df[df["Image_ID"].isin(id2lm)].reset_index(drop=True)
    df["sex"] = df["Image_ID"].str[1]
    fn = [c for c in df.columns if c not in ("Image_ID", "Attractiveness", "sex")]

    data = {}
    for sex, name in [("F", "FEMALE"), ("M", "MALE")]:
        sub = df[df["sex"] == sex].reset_index(drop=True)
        raw = np.stack([id2lm[i] for i in sub["Image_ID"]])
        data[name] = dict(
            y=sub["Attractiveness"].values,
            Xr=sub[fn].fillna(sub[fn].mean()).values,
            aligned=gpa(raw).reshape(len(sub), -1),
        )

    res = {n: {"ratio": [], "pca": [], "pls": []} for n in ("FEMALE", "MALE")}
    for rs in tqdm(seeds, desc="seeds"):
        for name in ("FEMALE", "MALE"):
            d = data[name]
            y, Xr, aligned = d["y"], d["Xr"], d["aligned"]
            oof = {k: np.zeros(len(y)) for k in ("ratio", "pca", "pls")}
            for tr, te in tqdm(KFold(5, shuffle=True, random_state=rs).split(np.arange(len(y))),
                               total=5, desc=f"{name} folds", leave=False):
                mean_tr = aligned[tr].mean(axis=0)
                pca = PCA(n_components=k_pca, random_state=rs).fit(aligned[tr])
                pls = PLSRegression(n_components=k_pls).fit(aligned[tr], y[tr])

                def build(proj, idx):
                    avg = np.linalg.norm(aligned[idx] - mean_tr, axis=1, keepdims=True)
                    return np.hstack([Xr[idx], avg, proj.transform(aligned[idx])])

                oof["ratio"][te] = _fit_xgb(Xr[tr], y[tr], Xr[te], rs)
                oof["pca"][te] = _fit_xgb(build(pca, tr), y[tr], build(pca, te), rs)
                oof["pls"][te] = _fit_xgb(build(pls, tr), y[tr], build(pls, te), rs)

            for key in ("ratio", "pca", "pls"):
                res[name][key].append(r2_score(y, oof[key]))

    for name in ("FEMALE", "MALE"):
        r = {k: np.array(v) for k, v in res[name].items()}
        d_pca, d_pls = r["pca"] - r["ratio"], r["pls"] - r["ratio"]
        gap = r["pls"] - r["pca"]
        sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
        print(f"\n=== {name}  (k_pca={k_pca}, k_pls={k_pls}, {len(seeds)} seeds) ===")
        print(f"  ratios only : R2 = {r['ratio'].mean():.3f} +/- {sd(r['ratio']):.3f}")
        print(f"  + PCA shape : R2 = {r['pca'].mean():.3f} +/- {sd(r['pca']):.3f}"
              f"   d vs ratios = {d_pca.mean():+.4f}")
        print(f"  + PLS shape : R2 = {r['pls'].mean():.3f} +/- {sd(r['pls']):.3f}"
              f"   d vs ratios = {d_pls.mean():+.4f}")
        print(f"  PLS - PCA   : {gap.mean():+.4f} +/- {sd(gap):.4f}")


def _shape_oof_r2(d, rs, make_proj):
    """
    Honest 5-fold OOF R2 for ratios (+ averageness + shape projection) on one sex,
    one seed. make_proj(X_train, y_train) returns a fitted projector with .transform
    (PCA or PLS), or None for the ratios-only baseline. The projector is refit on
    each fold's TRAIN split, so nothing leaks — mandatory for PLS.
    """
    y, Xr, aligned = d["y"], d["Xr"], d["aligned"]
    oof = np.zeros(len(y))
    for tr, te in tqdm(KFold(5, shuffle=True, random_state=rs).split(np.arange(len(y))),
                       total=5, desc="folds", leave=False):
        mean_tr = aligned[tr].mean(axis=0)
        proj = make_proj(aligned[tr], y[tr])

        def build(idx):
            if proj is None:
                return Xr[idx]
            avg = np.linalg.norm(aligned[idx] - mean_tr, axis=1, keepdims=True)
            return np.hstack([Xr[idx], avg, proj.transform(aligned[idx])])

        oof[te] = _fit_xgb(build(tr), y[tr], build(te), rs)
    return r2_score(y, oof)


def run_pls_k_sweep(k_list=(6, 8, 10, 12, 15), seeds=RS, include_ref=True):
    """
    Sweep the PLS component count to find where OOF R2 stops paying.

    For each k in k_list, reports honest 10-seed 5-fold OOF R2 of ratios + PLS(k)
    shape per sex. With include_ref=True, ratios-only and PCA(15) are computed once
    as reference lines (set False to skip them when you already have those numbers).
    Because PLS orders axes by relevance, you can push k for R2 and still interpret
    only the leading axes.
    """
    npz = np.load("landmarks_scut.npz", allow_pickle=True)
    ids, lm = npz["ids"], npz["landmarks"]
    id2lm = {i: lm[k] for k, i in enumerate(ids)}

    df = pd.read_csv("training_data_scut.csv")
    df = df[df["Image_ID"].isin(id2lm)].reset_index(drop=True)
    df["sex"] = df["Image_ID"].str[1]
    fn = [c for c in df.columns if c not in ("Image_ID", "Attractiveness", "sex")]

    data = {}
    for sex, name in [("F", "FEMALE"), ("M", "MALE")]:
        sub = df[df["sex"] == sex].reset_index(drop=True)
        raw = np.stack([id2lm[i] for i in sub["Image_ID"]])
        data[name] = dict(
            y=sub["Attractiveness"].values,
            Xr=sub[fn].fillna(sub[fn].mean()).values,
            aligned=gpa(raw).reshape(len(sub), -1),
        )

    # Reference lines (ratios only, PCA(15)) — computed once, unless skipped.
    ref = {n: {"ratio": [], "pca15": []} for n in ("FEMALE", "MALE")}
    if include_ref:
        for rs in tqdm(seeds, desc="reference seeds"):
            for name in ("FEMALE", "MALE"):
                ref[name]["ratio"].append(
                    _shape_oof_r2(data[name], rs, lambda Xt, yt: None))
                ref[name]["pca15"].append(
                    _shape_oof_r2(data[name], rs,
                                  lambda Xt, yt, rs=rs: PCA(15, random_state=rs).fit(Xt)))

    # PLS sweep.
    sweep = {n: {k: [] for k in k_list} for n in ("FEMALE", "MALE")}
    for k in tqdm(k_list, desc="k_pls"):
        for rs in tqdm(seeds, desc=f"k={k} seeds", leave=False):
            for name in ("FEMALE", "MALE"):
                sweep[name][k].append(
                    _shape_oof_r2(data[name], rs,
                                  lambda Xt, yt, k=k: PLSRegression(k).fit(Xt, yt)))

    sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
    for name in ("FEMALE", "MALE"):
        print(f"\n=== {name}  ({len(seeds)} seeds) ===")
        rt = np.array(ref[name]["ratio"]) if include_ref else None
        if include_ref:
            pc = np.array(ref[name]["pca15"])
            print(f"  ratios only : R2 = {rt.mean():.3f} +/- {sd(rt):.3f}")
            print(f"  + PCA(15)   : R2 = {pc.mean():.3f} +/- {sd(pc):.3f}"
                  f"   d = {(pc - rt).mean():+.4f}")
        for k in k_list:
            v = np.array(sweep[name][k])
            dtxt = f"   d = {(v - rt).mean():+.4f}" if include_ref else ""
            print(f"  + PLS({k:>2})   : R2 = {v.mean():.3f} +/- {sd(v):.3f}{dtxt}")


def _ablation_data():
    """Per-sex (y, ratio matrix, GPA-aligned shapes) + the full 69-name column
    list, shared by the LOO scan and the prune verifier."""
    npz = np.load("landmarks_scut.npz", allow_pickle=True)
    ids, lm = npz["ids"], npz["landmarks"]
    id2lm = {i: lm[k] for k, i in enumerate(ids)}

    df = pd.read_csv("training_data_scut.csv")
    df = df[df["Image_ID"].isin(id2lm)].reset_index(drop=True)
    df["sex"] = df["Image_ID"].str[1]
    fn = [c for c in df.columns if c not in ("Image_ID", "Attractiveness", "sex")]
    shape_cols = ["averageness"] + [f"shape_pls_{i:02d}" for i in range(1, 26)]

    data = {}
    for sex, name in [("F", "FEMALE"), ("M", "MALE")]:
        sub = df[df["sex"] == sex].reset_index(drop=True)
        raw = np.stack([id2lm[i] for i in sub["Image_ID"]])
        data[name] = dict(
            y=sub["Attractiveness"].values,
            Xr=sub[fn].fillna(sub[fn].mean()).values,
            aligned=gpa(raw).reshape(len(sub), -1),
        )
    return data, fn + shape_cols


def _fold_frame(d, all_cols, idx, mean_tr, pls):
    """Full augmented feature DataFrame (ratios + averageness + PLS axes) for the
    given row indices, using a PLS already fit on this fold's train split."""
    avg = np.linalg.norm(d["aligned"][idx] - mean_tr, axis=1, keepdims=True)
    mat = np.hstack([d["Xr"][idx], avg, pls.transform(d["aligned"][idx])])
    return pd.DataFrame(mat, columns=all_cols)


def run_feature_ablation(seeds=(42, 45), threshold=0.0):
    """
    Leave-one-out feature importance by honest ΔR². Trains the full 69-feature
    model, then re-trains dropping each feature in turn, all with 5-fold OOF and
    per-fold PLS (no leakage). ΔR² = R2_full − R2_without_feature: >0 means the
    feature helps (removing it hurts); <=0 means it is useless or harmful.

    CAUTION: these are single-feature drops, so correlated features look more
    removable than they are — use verify_pruned() before trusting a batch removal.
    """
    data, all_cols = _ablation_data()
    result = {}
    for name in ("FEMALE", "MALE"):
        d = data[name]
        y, n = d["y"], len(d["y"])
        full_r2, feat_r2 = [], {c: [] for c in all_cols}
        for rs in tqdm(seeds, desc=f"{name} seeds"):
            oof_full = np.zeros(n)
            oof_feat = {c: np.zeros(n) for c in all_cols}
            for tr, te in tqdm(KFold(5, shuffle=True, random_state=rs).split(np.arange(n)),
                               total=5, desc="folds", leave=False):
                mean_tr = d["aligned"][tr].mean(0)
                pls = PLSRegression(n_components=25).fit(d["aligned"][tr], y[tr])
                Xtr = _fold_frame(d, all_cols, tr, mean_tr, pls)
                Xte = _fold_frame(d, all_cols, te, mean_tr, pls)
                oof_full[te] = _fit_xgb(Xtr, y[tr], Xte, rs)
                for c in tqdm(all_cols, desc="features", leave=False):
                    oof_feat[c][te] = _fit_xgb(Xtr.drop(columns=[c]), y[tr],
                                               Xte.drop(columns=[c]), rs)
            full_r2.append(r2_score(y, oof_full))
            for c in all_cols:
                feat_r2[c].append(r2_score(y, oof_feat[c]))

        full_mean = float(np.mean(full_r2))
        rows = []
        for c in all_cols:
            arr = np.array(feat_r2[c])
            dr2 = full_mean - arr.mean()
            sd = arr.std(ddof=1) if len(arr) > 1 else 0.0
            rows.append((c, dr2, sd))
        rows.sort(key=lambda t: t[1])                 # most removable first
        result[name] = (full_mean, rows)

        print(f"\n=== {name}: leave-one-out dR2  "
              f"(full R2 = {full_mean:.4f}, {len(seeds)} seeds) ===")
        print("  dR2 = R2_full - R2_without;  >0 helps, <=0 useless/harmful")
        for c, dr2, sd in rows:
            flag = "   <-- drop candidate" if dr2 <= threshold else ""
            print(f"  {c:34} {dr2:+.4f} +/- {sd:.4f}{flag}")
    return result


def verify_pruned(drop_cols, seeds=RS):
    """
    Rigorous check on a batch removal: full vs pruned model, multi-seed 5-fold OOF
    per sex. Prints R2 for both and the delta — if pruning is safe the delta is
    ~0 (within noise); a clear negative means correlated features were removed.
    """
    data, all_cols = _ablation_data()
    keep = [c for c in all_cols if c not in set(drop_cols)]
    dropped = [c for c in drop_cols if c in all_cols]
    print(f"dropping {len(dropped)} features: {dropped}")

    for name in ("FEMALE", "MALE"):
        d = data[name]
        y, n = d["y"], len(d["y"])
        full, pruned = [], []
        for rs in tqdm(seeds, desc=f"{name} seeds"):
            oof_f, oof_p = np.zeros(n), np.zeros(n)
            for tr, te in KFold(5, shuffle=True, random_state=rs).split(np.arange(n)):
                mean_tr = d["aligned"][tr].mean(0)
                pls = PLSRegression(n_components=25).fit(d["aligned"][tr], y[tr])
                Xtr = _fold_frame(d, all_cols, tr, mean_tr, pls)
                Xte = _fold_frame(d, all_cols, te, mean_tr, pls)
                oof_f[te] = _fit_xgb(Xtr, y[tr], Xte, rs)
                oof_p[te] = _fit_xgb(Xtr[keep], y[tr], Xte[keep], rs)
            full.append(r2_score(y, oof_f))
            pruned.append(r2_score(y, oof_p))
        f, p = np.array(full), np.array(pruned)
        sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
        print(f"\n=== {name}  ({len(keep)} kept / {len(dropped)} dropped) ===")
        print(f"  full   : R2 = {f.mean():.4f} +/- {sd(f):.4f}")
        print(f"  pruned : R2 = {p.mean():.4f} +/- {sd(p):.4f}   d = {(p - f).mean():+.4f}")


# Shape axes flagged as non-contributing (LOO dR2 <= 0) from run_feature_ablation,
# per sex. Only shape_pls_* axes — averageness and the hand-crafted ratios are
# kept. NOTE male shape_pls_01 is here despite being the #1 gain-importance
# feature: a single-drop artefact of correlated axes. run_shape_prune_test checks
# whether removing the whole batch actually costs R2.
FEMALE_SHAPE_DROP = [f"shape_pls_{i:02d}" for i in
                     (14, 19, 20, 9, 10, 2, 16, 11, 7, 24, 3, 22, 21, 15)]
MALE_SHAPE_DROP = [f"shape_pls_{i:02d}" for i in
                   (6, 5, 13, 24, 14, 12, 7, 18, 4, 20, 21, 22, 17, 9, 10, 16,
                    1, 25, 19, 23, 8)]


def run_shape_prune_test(seeds=RS):
    """
    Full vs shape-pruned model, per sex, multi-seed 5-fold OOF.

    'Pruned' drops the non-contributing shape_pls_* axes (FEMALE/MALE_SHAPE_DROP);
    every hand-crafted ratio + averageness is kept, and the PLS basis is still fit
    at 25 components per fold (only the flagged score COLUMNS are removed before
    XGB). Prints R2 for both and the paired dR2 — if ~0, the black-box axes were
    dead weight and can go; a clear negative means they were collectively carrying
    signal (the correlated-feature trap).
    """
    data, all_cols = _ablation_data()
    drop_by_sex = {"FEMALE": FEMALE_SHAPE_DROP, "MALE": MALE_SHAPE_DROP}
    for name in ("FEMALE", "MALE"):
        drop = [c for c in drop_by_sex[name] if c in all_cols]
        keep = [c for c in all_cols if c not in set(drop)]
        d = data[name]
        y, n = d["y"], len(d["y"])
        full, pruned = [], []
        for rs in tqdm(seeds, desc=f"{name} seeds"):
            oof_f, oof_p = np.zeros(n), np.zeros(n)
            for tr, te in KFold(5, shuffle=True, random_state=rs).split(np.arange(n)):
                mean_tr = d["aligned"][tr].mean(0)
                pls = PLSRegression(n_components=25).fit(d["aligned"][tr], y[tr])
                Xtr = _fold_frame(d, all_cols, tr, mean_tr, pls)
                Xte = _fold_frame(d, all_cols, te, mean_tr, pls)
                oof_f[te] = _fit_xgb(Xtr, y[tr], Xte, rs)
                oof_p[te] = _fit_xgb(Xtr[keep], y[tr], Xte[keep], rs)
            full.append(r2_score(y, oof_f))
            pruned.append(r2_score(y, oof_p))
        f, p = np.array(full), np.array(pruned)
        sd = lambda a: a.std(ddof=1) if len(a) > 1 else 0.0
        kept_shape = len([c for c in keep if c.startswith("shape_pls")])
        print(f"\n=== {name}: dropped {len(drop)} shape axes, kept {kept_shape} "
              f"({len(keep)} features total, {len(seeds)} seeds) ===")
        print(f"  dropped: {sorted(drop)}")
        print(f"  full  (69 feat) : R2 = {f.mean():.4f} +/- {sd(f):.4f}")
        print(f"  pruned ({len(keep)} feat): R2 = {p.mean():.4f} +/- {sd(p):.4f}")
        print(f"  dR2 (pruned - full): {(p - f).mean():+.4f} +/- {sd(p - f):.4f}")


def run_shape_addback(seeds=(42, 45, 33)):
    """
    Forward-selection add-back: which dropped shape axes to restore, and in what
    order. Starting from the pruned model (ratios + averageness + the kept axes),
    each dropped axis is added back on its own and ranked by the R2 it RECOVERS —
    the marginal value LOO hid, because here the correlated twins are already gone.
    Then the axes are added cumulatively in that order so you can read off how few
    restore most of the lost R2. Per-fold PLS frames are built once and reused, so
    only cheap XGB refits repeat.
    """
    data, all_cols = _ablation_data()
    drop_by_sex = {"FEMALE": FEMALE_SHAPE_DROP, "MALE": MALE_SHAPE_DROP}
    for name in ("FEMALE", "MALE"):
        d = data[name]
        y, n = d["y"], len(d["y"])
        dropped = [c for c in drop_by_sex[name] if c in all_cols]
        base = [c for c in all_cols if c not in set(dropped)]

        # Build the augmented frames once per (seed, fold); PLS is not refit again.
        folds_by_seed = {}
        for rs in tqdm(seeds, desc=f"{name} build folds"):
            folds = []
            for tr, te in KFold(5, shuffle=True, random_state=rs).split(np.arange(n)):
                mean_tr = d["aligned"][tr].mean(0)
                pls = PLSRegression(n_components=25).fit(d["aligned"][tr], y[tr])
                folds.append((tr, te,
                              _fold_frame(d, all_cols, tr, mean_tr, pls),
                              _fold_frame(d, all_cols, te, mean_tr, pls)))
            folds_by_seed[rs] = folds

        def r2_of(cols):
            r2s = []
            for rs in seeds:
                oof = np.zeros(n)
                for tr, te, Xtr, Xte in folds_by_seed[rs]:
                    oof[te] = _fit_xgb(Xtr[cols], y[tr], Xte[cols], rs)
                r2s.append(r2_score(y, oof))
            return float(np.mean(r2s))

        base_r2, full_r2 = r2_of(base), r2_of(all_cols)
        gains = [(c, r2_of(base + [c]) - base_r2)
                 for c in tqdm(dropped, desc=f"{name} rank", leave=False)]
        gains.sort(key=lambda t: t[1], reverse=True)

        print(f"\n=== {name}: shape axis add-back ({len(seeds)} seeds) ===")
        print(f"  pruned base ({len(base)} feat): R2 = {base_r2:.4f}")
        print(f"  full  (69 feat)             : R2 = {full_r2:.4f}   gap = {full_r2 - base_r2:+.4f}")
        print("  --- marginal R2 each dropped axis recovers over the pruned base ---")
        for c, g in gains:
            print(f"    {c:16} {g:+.4f}")

        print("  --- cumulative (add back best-first; R2 exact, order approximate) ---")
        cur, gap = list(base), (full_r2 - base_r2)
        for i, (c, _) in enumerate(gains, 1):
            cur.append(c)
            r = r2_of(cur)
            rec = (r - base_r2) / gap * 100 if gap else 0.0
            mark = "   <-- within noise of full" if r >= full_r2 - 0.002 else ""
            print(f"    +{i:2} {c:16}: R2 = {r:.4f}  ({rec:3.0f}% of gap){mark}")


def _sex_shape_scores(sex):
    """
    Load the (retrained) bundle and this sex's training faces, and return
    (bundle, df, flat, scores, mean_flat): the GPA-aligned flattened shapes, the
    PLS scores per face (matching shape_pls_01..N), and the mean shape.
    """
    bundle = joblib.load(MODEL_PATHS[sex])
    M = bundle["shape_ref_mean"]
    proj = bundle.get("shape_pls") or bundle["shape_pca"]   # PLS now; PCA = legacy

    id2lm = load_landmarks()
    df = pd.read_csv(Path(__file__).resolve().parent / "training_data_scut.csv")
    letter = "M" if sex == "male" else "F"           # bundle uses word, CSV uses letter
    df = df[df["Image_ID"].str[1] == letter]
    df = df[df["Image_ID"].isin(id2lm)].reset_index(drop=True)

    ids = df["Image_ID"].tolist()
    raw = np.stack([id2lm[i] for i in ids]).astype(np.float64)
    flat = np.stack([align_to_reference(c, M) for c in raw]).reshape(len(raw), -1)
    scores = proj.transform(flat)
    return bundle, df, flat, scores, flat.mean(axis=0)


def _axis_deformation(flat, scores, mean_flat, i, n_sigma=2.0):
    """
    Empirical deformation for shape axis i: the OLS slope of each landmark
    coordinate on score i — how the shape moves per unit of that score. Method-
    agnostic (works for PLS or PCA) and stays in original coordinate units, so no
    projector-specific scaling is needed. Returns (minus, plus) as (P, 2) arrays
    at -/+ n_sigma standard deviations of the score.
    """
    t = scores[:, i]
    tc = t - t.mean()
    direction = (flat - mean_flat).T @ tc / (tc @ tc)      # (2P,)
    step = n_sigma * t.std() * direction
    return (mean_flat - step).reshape(-1, 2), (mean_flat + step).reshape(-1, 2)


def run_interpretability_and_plot(sex):
    """Render a -2σ/+2σ deformation plot per PLS shape axis into shape_axes_plots/."""
    out_dir = PROJECT_ROOT / "shape_axes_plots"
    out_dir.mkdir(exist_ok=True)

    _, _, flat, scores, mean_flat = _sex_shape_scores(sex)
    n = scores.shape[1]
    for i in range(n):
        minus, plus = _axis_deformation(flat, scores, mean_flat, i)

        fig, ax = plt.subplots(figsize=(4.2, 4.8))
        ax.scatter(minus[:, 0], minus[:, 1], s=6, color="#2a6fdb", label="−2σ")
        ax.scatter(plus[:, 0], plus[:, 1], s=6, color="#e4572e", label="+2σ")
        # Arrows from -2σ to +2σ show how each landmark moves along this axis.
        for a, b in zip(minus, plus):
            ax.annotate("", xy=(b[0], b[1]), xytext=(a[0], a[1]),
                        arrowprops=dict(arrowstyle="->", color="gray",
                                        lw=0.4, alpha=0.5))
        ax.set_aspect("equal")
        ax.invert_yaxis()          # image y grows downward -> flip so the face is upright
        ax.axis("off")
        ax.set_title(f"{sex}  ·  shape_pls_{i + 1:02d}")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"{sex}_shape_pls_{i + 1:02d}.png", dpi=130)
        plt.close(fig)

    print(f"saved {n} axis plots -> {out_dir}")


def correlate_axes_with_ratios(sex):
    """
    Name each PLS shape axis objectively: for every face, correlate its axis score
    (from the BUNDLE's shape model, so it matches shape_pls_01..N) against every
    named ratio, and print the top-3 correlated ratios per axis alongside the
    model's global (gain) importance for that axis. Sorted by importance, so the
    axes the model actually pays for come first.
    """
    bundle, df, _, scores, _ = _sex_shape_scores(sex)
    imp = dict(zip(bundle["feature_names"], bundle["xgboost"].feature_importances_))

    ratio_cols = [c for c in df.columns
                  if c not in ("Image_ID", "Attractiveness", "sex")]
    R = df[ratio_cols].fillna(df[ratio_cols].mean()).values

    rows = []
    for k in range(scores.shape[1]):
        name = f"shape_pls_{k + 1:02d}"
        corr = sorted(
            ((c, np.corrcoef(scores[:, k], R[:, j])[0, 1])
             for j, c in enumerate(ratio_cols)),
            key=lambda t: abs(t[1]), reverse=True)
        top = ", ".join(f"{c} ({r:+.2f})" for c, r in corr[:3])
        rows.append((name, imp.get(name, 0.0), top))

    rows.sort(key=lambda r: r[1], reverse=True)   # most-important axis first
    print(f"\n=== {sex}: shape axes (by model importance) ===")
    print(f"{'axis':14} {'import':>7}   top-correlated ratios")
    for name, im, top in rows:
        print(f"{name:14} {im:7.3f}   {top}")


EYELID_BROW = ["upper_eyelid_exposure", "eyelid_brow_distance", "eyelid_brow_ratio"]
# Variant: crease -> the brow's lower edge (52 / 282) instead of 223 / 443,
# which sit below the brow hairs. Computed here only, for comparison.
EYELID_BROW_EDGE = ["brow_edge_distance", "brow_edge_ratio"]


def _brow_edge_variant(raw):
    """(n, 2): crease->brow-lower-edge distance / IPD, and that over the exposure."""
    d = lambda a, b: np.linalg.norm(raw[:, a] - raw[:, b], axis=1)
    ipd = d(468, 473)
    exposure = (d(159, 27) + d(386, 257)) / 2
    brow = (d(27, 52) + d(257, 282)) / 2
    return np.column_stack([brow / ipd, brow / exposure])


def run_eyelid_brow_test(seeds=RS):
    """
    How much the lid-to-brow height / brow features add, measured the same
    way the deployed model is built (train.py's features, named shape axes only,
    PLS refit on every fold's train split, XGB params matched; single-threaded).

    For each seed: 5-fold OOF R2 of the deployed 51-feature baseline, baseline +
    each new feature alone, + all three, + the brow-edge variant, and the three
    on their own (no other features). dR2 is paired per seed (same folds) and
    reported as mean +/- SD (ddof=1). Also the new features' share of mean |SHAP|
    in the +all-three model, and plain correlations with the rating.
    """
    from scipy.stats import pearsonr
    from shape_utils import fit_shape_model
    from train import NAMED_SHAPE, augment, load_features

    sets = load_features()
    for label, (X, y, raw) in zip(("FEMALE", "MALE"), sets):
        X = X.copy()
        X[EYELID_BROW_EDGE] = _brow_edge_variant(raw)
        base = [c for c in X.columns if c not in EYELID_BROW + EYELID_BROW_EDGE]
        shape = NAMED_SHAPE[label]
        configs = {
            "baseline (deployed 51)": base + shape,
            "+ upper_eyelid_exposure": base + shape + EYELID_BROW[:1],
            "+ eyelid_brow_distance": base + shape + EYELID_BROW[1:2],
            "+ eyelid_brow_ratio": base + shape + EYELID_BROW[2:],
            "+ all three": base + shape + EYELID_BROW,
            "+ brow-edge variant": base + shape + EYELID_BROW[:1] + EYELID_BROW_EDGE,
            "the three alone": EYELID_BROW,
        }

        print(f"\n=== {label}  (n={len(y)}) — correlation with rating ===")
        race = X.index.str[0]
        for c in EYELID_BROW + EYELID_BROW_EDGE:
            v = X[c].values
            r_all = pearsonr(v, y)[0]
            r_in = [pearsonr(v[race == g], y[race == g])[0] for g in ("A", "C")]
            r_ear = pearsonr(v, X["ear_avg"].values)[0]
            print(f"  {c:24} mean {v.mean():.3f} sd {v.std():.3f} | r = {r_all:+.3f}"
                  f"  (Asian {r_in[0]:+.3f}, Caucasian {r_in[1]:+.3f}) | r with ear_avg {r_ear:+.2f}")

        r2 = {k: [] for k in configs}
        shap_share = []
        for rs in tqdm(seeds, desc=f"{label} seeds"):
            oof = {k: np.zeros(len(y)) for k in configs}
            for tr, te in KFold(5, shuffle=True, random_state=rs).split(X):
                M, proj = fit_shape_model(raw[tr], y.iloc[tr].values)
                Xtr = augment(X.iloc[tr], raw[tr], M, proj, label)
                Xte = augment(X.iloc[te], raw[te], M, proj, label)
                for k, cols in configs.items():
                    Xt, Xv, yt, yv = train_test_split(Xtr[cols], y.iloc[tr], test_size=0.2,
                                                      random_state=rs)
                    m = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                                         subsample=0.8, colsample_bytree=0.7, reg_lambda=2,
                                         early_stopping_rounds=50, random_state=rs, n_jobs=1)
                    m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
                    oof[k][te] = m.predict(Xte[cols])
                    if k == "+ all three":
                        sv = m.get_booster().predict(xgb.DMatrix(Xte[cols]), pred_contribs=True)
                        mabs = np.abs(sv[:, :-1]).mean(0)
                        shap_share.append(pd.Series(mabs / mabs.sum(), index=cols))
            for k in configs:
                r2[k].append(r2_score(y, oof[k]))

        b = np.array(r2["baseline (deployed 51)"])
        print(f"\n=== {label} — 5-fold OOF R2 over {len(seeds)} seeds ===")
        for k in configs:
            a = np.array(r2[k])
            line = f"  {k:26} R2 {a.mean():.4f}"
            if k != "baseline (deployed 51)" and k != "the three alone":
                dd = a - b
                line += f"   dR2 {dd.mean():+.4f} +/- {dd.std(ddof=1):.4f}   (better in {(dd > 0).sum()}/{len(dd)} seeds)"
            print(line)
        share = pd.concat(shap_share, axis=1).mean(1).sort_values(ascending=False)
        print(f"  --- share of mean |SHAP| in the +all-three model ({len(share)} features) ---")
        for c in EYELID_BROW:
            print(f"    {c:24} {share[c] * 100:5.2f}%   rank {list(share.index).index(c) + 1}/{len(share)}")


def run_solo_r2(seeds=RS, out_csv=None):
    """
    What each feature explains BY ITSELF: for every feature of the deployed model
    (plus the three eyelid/brow candidates), a 1-feature XGB with train.py's params,
    5-fold OOF R2 averaged over the seeds. Named shape axes come from a PLS refit
    on each fold's train split, as in the real pipeline. Also the plain Pearson r
    with the rating, for the direction. Writes one row per (sex, feature) to
    out_csv if given.

    Solo R2 is not importance inside the full model: correlated features share
    signal, so a feature can explain a lot alone and add little on top of the rest.
    """
    from scipy.stats import pearsonr
    from shape_utils import fit_shape_model
    from train import NAMED_SHAPE, augment, load_features

    rows = []
    for label, (X, y, raw) in zip(("FEMALE", "MALE"), load_features()):
        cols = list(X.columns) + NAMED_SHAPE[label]
        r2 = {c: [] for c in cols}
        full = None
        for rs in tqdm(seeds, desc=f"{label} seeds"):
            oof = {c: np.zeros(len(y)) for c in cols}
            for tr, te in KFold(5, shuffle=True, random_state=rs).split(X):
                M, proj = fit_shape_model(raw[tr], y.iloc[tr].values)
                Xtr = augment(X.iloc[tr], raw[tr], M, proj, label)
                Xte = augment(X.iloc[te], raw[te], M, proj, label)
                for c in cols:
                    oof[c][te] = _fit_xgb(Xtr[[c]], y.iloc[tr], Xte[[c]], rs)
            for c in cols:
                r2[c].append(r2_score(y, oof[c]))
        if full is None:   # shape scores on all faces, only for the correlation column
            M, proj = fit_shape_model(raw, y.values)
            full = augment(X, raw, M, proj, label)
        for c in cols:
            v = full[c].values
            ok = ~np.isnan(v)
            a = np.array(r2[c])
            rows.append(dict(sex=label, feature=c, solo_r2=a.mean(),
                             solo_r2_sd=a.std(ddof=1) if len(a) > 1 else 0.0,
                             pearson_r=pearsonr(v[ok], y.values[ok])[0]))

    res = pd.DataFrame(rows)
    for label in ("FEMALE", "MALE"):
        sub = res[res.sex == label].sort_values("solo_r2", ascending=False)
        print(f"\n=== {label}: R2 of each feature by itself ({len(seeds)} seeds) ===")
        for i, r in enumerate(sub.itertuples(), 1):
            print(f"  {i:2}. {r.feature:34} R2 {r.solo_r2:+.4f} +/- {r.solo_r2_sd:.4f}   r {r.pearson_r:+.3f}")
    if out_csv:
        res.to_csv(out_csv, index=False)
    return res


def run_eyelid_brow_grid(n_models=3):
    """
    Lid-to-brow height (the upper_eyelid_exposure feature) x eyelid-to-brow
    distance, in three views per cell.

    The two are ~0.9 correlated in MediaPipe's mesh (the lid-to-brow region scales
    as one), so splitting both into absolute tertiles leaves the off-diagonal cells
    (high exposure + low brow) nearly empty. Instead: exposure tertiles (per sex),
    then brow-distance tertiles WITHIN each exposure tertile - "the same lid show,
    with the brow lower / higher than usual for it". Every cell is populated and the
    model is only asked about combinations that occur. Views:
      1. raw: mean rating of the faces in each cell;
      2. ethnicity-adjusted: mean of (rating - its race group's mean), since
         lid-to-brow height differs a lot between SCUT's Asian and Caucasian faces;
      3. model: what the full model (+ the three features) predicts when ONLY these
         two are set to the cell's values for every face (partial dependence; the
         ratio is set to distance / exposure to stay consistent), relative to mid/mid.
    Plus a linear regression with an interaction term (standardised, with an
    ethnicity control) to test whether the combination matters beyond each alone.
    """
    from scipy import stats
    from shape_utils import fit_shape_model
    from train import NAMED_SHAPE, augment, load_features

    E, D, R = EYELID_BROW
    levels = ("low", "mid", "high")
    for label, (X, y, raw) in zip(("FEMALE", "MALE"), load_features()):
        yv = y.values
        race = X.index.str[0].values
        adj = yv - pd.Series(yv).groupby(race).transform("mean").values
        e, d = X[E].values, X[D].values
        eb = np.asarray(pd.qcut(e, 3, labels=levels))
        db = np.empty(len(d), dtype=object)           # brow tertile within exposure tertile
        qd = np.zeros((3, 3))                          # its tertile centres, per exposure level
        for i, lv in enumerate(levels):
            m = eb == lv
            db[m] = np.asarray(pd.qcut(d[m], 3, labels=levels))
            qd[i] = np.quantile(d[m], [1 / 6, 3 / 6, 5 / 6])
        print(f"\n=== {label}  (n={len(y)}, mean rating {yv.mean():.2f}) ===")
        print(f"  corr(exposure, brow distance) = {np.corrcoef(e, d)[0, 1]:+.2f};  "
              f"Asian share per exposure tertile: "
              + ", ".join(f"{lv} {np.mean(race[eb == lv] == 'A') * 100:.0f}%" for lv in levels))

        # model partial dependence
        M, proj = fit_shape_model(raw, yv)
        Xa = augment(X, raw, M, proj, label)
        cols = [c for c in Xa.columns if c not in EYELID_BROW] + EYELID_BROW
        Xa = Xa[cols]
        qe = np.quantile(e, [1 / 6, 3 / 6, 5 / 6])
        pd_grid = np.zeros((3, 3))
        for rs in RS[:n_models]:
            Xt, Xv, yt, yvv = train_test_split(Xa, y, test_size=0.2, random_state=rs)
            m = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                                 subsample=0.8, colsample_bytree=0.7, reg_lambda=2,
                                 early_stopping_rounds=50, random_state=rs, n_jobs=1)
            m.fit(Xt, yt, eval_set=[(Xv, yvv)], verbose=False)
            for i, ev in enumerate(qe):
                for j, dv in enumerate(qd[i]):
                    Xg = Xa.copy()
                    Xg[E], Xg[D], Xg[R] = ev, dv, dv / ev
                    pd_grid[i, j] += m.predict(Xg).mean() / n_models
        pd_grid -= pd_grid[1, 1]

        print(f"  {'exposure':9} {'brow*':9} {'n':>5} {'exp xIPD':>8} {'brow xIPD':>9} {'raw mean':>9} "
              f"{'vs all':>7} {'eth-adj':>8} {'model':>7}    (*for that exposure)")
        for i, el in enumerate(levels):
            for j, dl in enumerate(levels):
                cell = (eb == el) & (db == dl)
                print(f"  {el:9} {dl:9} {cell.sum():5d} {qe[i]:8.3f} {qd[i, j]:9.3f} {yv[cell].mean():9.2f} "
                      f"{yv[cell].mean() - yv.mean():+7.2f} {adj[cell].mean():+8.2f} {pd_grid[i, j]:+7.2f}")

        # OLS: rating ~ z_exp + z_dist + z_exp*z_dist (+ Asian dummy)
        ze, zd = (e - e.mean()) / e.std(), (d - d.mean()) / d.std()
        A = np.column_stack([np.ones_like(ze), ze, zd, ze * zd, (race == "A").astype(float)])
        beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
        resid = yv - A @ beta
        dof = len(yv) - A.shape[1]
        se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * (resid @ resid) / dof)
        p = 2 * stats.t.sf(np.abs(beta / se), dof)
        print("  linear model (points of rating per 1 SD, Asian/Caucasian controlled):")
        for name, b_, s_, p_ in zip(["intercept", "exposure", "brow distance",
                                     "exposure x distance", "Asian"], beta, se, p):
            if name != "intercept":
                print(f"    {name:20} {b_:+.3f} +/- {s_:.3f}   p = {p_:.2g}")


def main(rs):
    npz = np.load("landmarks_scut.npz", allow_pickle=True)
    lm_ids = list(npz["ids"])
    lm = npz["landmarks"]  # (N, 478, 2)
    id2lm = {i: lm[k] for k, i in enumerate(lm_ids)}

    df = pd.read_csv("training_data_scut.csv")
    df = df[df["Image_ID"].isin(id2lm)].reset_index(drop=True)
    df["sex"] = df["Image_ID"].str[1]
    fn = [c for c in df.columns if c not in ("Image_ID", "Attractiveness", "sex")]

    male_stats = []
    female_stats = []
    for sex, name in [("F", "FEMALE"), ("M", "MALE")]:
        sub = df[df["sex"] == sex].reset_index(drop=True)
        y = sub["Attractiveness"].values
        Xratio = sub[fn].fillna(sub[fn].mean()).values

        # GPA align this sex's faces once (pose normalisation, label-free).
        raw = np.stack([id2lm[i] for i in sub["Image_ID"]])
        aligned = gpa(raw).reshape(len(sub), -1)  # (n, 956)

        # Baseline: ratios only.
        base = xgb_oof(Xratio, y, rs)

        # Augmented: ratios + averageness + shape-PCA, fit per fold.
        oof = np.zeros(len(y))
        for tr, te in KFold(5, shuffle=True, random_state=rs).split(Xratio):
            mean_tr = aligned[tr].mean(axis=0)
            pca = PCA(n_components=N_PCA, random_state=rs).fit(aligned[tr])

            def feats(idx):
                avg = np.linalg.norm(aligned[idx] - mean_tr, axis=1, keepdims=True)
                pcs = pca.transform(aligned[idx])
                return np.hstack([Xratio[idx], avg, pcs])

            Xtr_aug, Xte_aug = feats(tr), feats(te)
            ytr = y[tr]
            Xt, Xv, yt, yv = train_test_split(Xtr_aug, ytr, test_size=0.2, random_state=rs)
            m = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                                 subsample=0.8, colsample_bytree=0.7, reg_lambda=2,
                                 early_stopping_rounds=50, random_state=rs)
            m.fit(Xt, yt, eval_set=[(Xv, yv)], verbose=False)
            oof[te] = m.predict(Xte_aug)

        def rep(p):
            return (r2_score(y, p), mean_absolute_error(y, p),
                    mean_squared_error(y, p) ** 0.5)

        r2b, maeb, rmseb = rep(base)
        r2a, maea, rmsea = rep(oof)
        print(f"\n=== {name} (n={len(sub)}) ===")
        print(f"  ratios only      : R2={r2b:.3f}  MAE={maeb:.3f}  RMSE={rmseb:.3f}")
        print(f"  + shape features : R2={r2a:.3f}  MAE={maea:.3f}  RMSE={rmsea:.3f}")
        print(f"  delta            : R2 {r2a - r2b:+.3f}  MAE {maea - maeb:+.3f}")
        if sex == "M":
            male_stats.extend((r2b, maeb, rmseb, r2a, maea, rmsea))
        else: 
            female_stats.extend((r2b, maeb, rmseb, r2a, maea, rmsea))
    return male_stats, female_stats


if __name__ == "__main__":
    run_interpretability_and_plot("male")
    run_interpretability_and_plot("female")

    # msr2b = 0 
    # msmaeb = 0
    # msrmseb = 0
    # msr2a = 0
    # msmaea = 0
    # msrmsea = 0
    # fsr2b = 0 
    # fsmaeb = 0
    # fsrmseb = 0
    # fsr2a = 0
    # fsmaea = 0
    # fsrmsea = 0
    # mdr_s = []
    # fdr_s = []
    # male_stats = []
    # female_stats = []
    # for rs in RS:
    #     male_stats, female_stats = main(rs)
    #     msr2b += male_stats[0]
    #     msmaeb += male_stats[1]
    #     msrmseb += male_stats[2]
    #     msr2a += male_stats[3]
    #     msmaea += male_stats[4]
    #     msrmsea += male_stats[5]
    #     mdr_s.append(male_stats[0] - male_stats[3])

    #     fsr2b += female_stats[0]
    #     fsmaeb += female_stats[1]
    #     fsrmseb += female_stats[2]
    #     fsr2a += female_stats[3]
    #     fsmaea += female_stats[4]
    #     fsrmsea += female_stats[5]
    #     fdr_s.append(female_stats[0] - female_stats[3])
    
    # mstd = np.std(mdr_s, ddof=1) # used ddof = 1 because 10 seeds are NOT the entire population of seeds
    # fstd = np.std(fdr_s, ddof=1)

    # print("MALE")
    # print(f"  ratios only      : R2={msr2b/len(RS):.3f}   MAE={msmaeb/len(RS):.3f}  RMSE={msrmseb/len(RS):.3f}")
    # print(f"  + shape features : R2={msr2a/len(RS):.3f}  MAE={msmaea/len(RS):.3f}  RMSE={msrmsea/len(RS):.3f}")
    # print(f"  delta            : R2 {msr2a/len(RS) - msr2b/len(RS):+.3f}± {mstd:.3f} MAE {msmaea/len(RS) - msmaeb/len(RS):+.3f}")

    # print("FEMALE")
    # print(f"  ratios only      : R2={fsr2b/len(RS):.3f}   MAE={fsmaeb/len(RS):.3f}  RMSE={fsrmseb/len(RS):.3f}")
    # print(f"  + shape features : R2={fsr2a/len(RS):.3f}  MAE={fsmaea/len(RS):.3f}  RMSE={fsrmsea/len(RS):.3f}")
    # print(f"  delta            : R2 {fsr2a/len(RS) - fsr2b/len(RS):+.3f}± {fstd:.3f} MAE {fsmaea/len(RS) - fsmaeb/len(RS):+.3f}")

    
