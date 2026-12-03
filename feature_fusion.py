#!/usr/bin/env python3
"""
feature_fusion.py
=================
Hybrid ML + DL Feature Fusion for Face Anti-Spoofing Detection (NUAA Dataset)

Pipeline:
  [ML Branch]  Thepade's Sorted Block Truncation Coding (TSBTC)
               - Run cross-validation over all n_parts to find the peak accuracy n_parts
               - At that best n_parts, extract TSBTC features  ->  shape (N, 3*best_n)
               - Normalize:  features / 255  ->  values in [0.0, 1.0]

  [DL Branch]  ResNet50 / VGG19 trained checkpoint
               - Register forward hook on avgpool (ResNet) or last pool (VGG)
               - Extract raw float activations (NOT binarized)  ->  shape (N, 2048)

  [Fusion]     Concatenate both  ->  shape (N, 3*best_n + 2048)
               Train meta-classifiers with Stratified K-Fold CV
               Report: Accuracy, Precision, Recall, F1, ROC-AUC, FAR, FRR
               Compare with standalone ML and standalone DL baselines

Label convention (matching ml model/main.py):
    ClientRaw   -> genuine = 1  (positive)
    ImposterRaw -> spoof   = 0  (negative)
    FAR = spoof accepted as genuine  (FP / (FP + TN))
    FRR = genuine rejected as spoof  (FN / (FN + TP))

Usage:
    # Full run (all n_parts, all classifiers)
    python feature_fusion.py

    # Custom paths / quick smoke-test
    python feature_fusion.py --raw_dir ./raw --model_path ./checkpoints/best_resnet50_nuaa.pth
                              --model_name resnet50 --folds 5 --n_values 8,32,64 --batch_size 32

    # Skip baseline comparison (faster)
    python feature_fusion.py --skip_baselines

    # Save fused feature matrix to disk (for further experiments)
    python feature_fusion.py --save_features fused_features.npz
"""

import argparse
import os
import sys
import time
import warnings

import cv2
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# project-local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model

warnings.filterwarnings("ignore")

# constants
SEED       = 42
N_PARTS    = [2, 4, 8, 16, 20, 24, 32, 40, 48, 56, 64]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ============================================================================
#  SECTION 1  -  Dataset Loading
# ============================================================================

def load_dataset(data_dir):
    """
    Walk raw/ and collect image paths + labels + subject IDs.
    ClientRaw   -> genuine = 1
    ImposterRaw -> spoof   = 0
    Returns: (paths:list, labels:np.ndarray, subjects:np.ndarray)
    """
    paths, labels, subjects = [], [], []
    for root, _, files in os.walk(data_dir):
        parts_lower = [p.lower() for p in os.path.normpath(root).split(os.sep)]
        if "clientraw" in parts_lower:
            label = 1
        elif "imposterraw" in parts_lower:
            label = 0
        else:
            continue
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(root, f))
                labels.append(label)
                subjects.append(os.path.basename(root))

    if not paths:
        sys.exit(
            "[ERROR] No images found in: {}\n"
            "Expected layout:\n"
            "  raw/ClientRaw/<subject>/*.jpg\n"
            "  raw/ImposterRaw/<subject>/*.jpg".format(data_dir)
        )

    order    = np.argsort(paths)
    paths    = [paths[i] for i in order]
    labels   = np.array(labels)[order]
    subjects = np.array(subjects)[order]
    return paths, labels, subjects


# ============================================================================
#  SECTION 2  -  ML Branch  (TSBTC Feature Extraction)
# ============================================================================

def tsbtc_single(image_path, n_values):
    """
    TSBTC for one image (paper Section III-D, Eq. 1 & 2).

    Per colour channel (R, G, B):
      1. Flatten all pixels -> 1-D array  (Eq. 1: sort ascending)
      2. Split into n_parts equal chunks
      3. Take mean of each chunk           (Eq. 2)
      4. Concatenate [R_means, G_means, B_means] -> vector of length 3*n

    Returns: dict {n_parts: feature_vector} or None if image unreadable.
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        return None

    rgb        = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pixels     = rgb.reshape(-1, 3)          # (M*N, 3)
    sorted_pix = np.sort(pixels, axis=0)     # sort per channel -- Eq. 1

    out = {}
    for n in n_values:
        chunks = np.array_split(sorted_pix, n, axis=0)
        means  = np.stack([c.mean(axis=0) for c in chunks])  # (n, 3) -- Eq. 2
        out[n] = means.T.reshape(-1)                          # [R1..Rn, G1..Gn, B1..Bn]
    return out


def build_tsbtc_features(paths, n_values, n_jobs=-1):
    """
    Extract TSBTC features for all images in parallel.
    Returns:
        feats  - dict {n: np.ndarray shape (N_valid, 3*n)}
        valid  - boolean mask of successfully read images
    """
    print("  Extracting TSBTC features for n_parts = {} ...".format(n_values))
    t0      = time.time()
    results = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(tsbtc_single)(p, n_values) for p in paths
    )
    valid = np.array([r is not None for r in results])
    feats = {
        n: np.stack([r[n] for r in results if r is not None])
        for n in n_values
    }
    print("  Done in {:.1f}s  |  {} usable images".format(time.time() - t0, int(valid.sum())))
    return feats, valid


def find_best_n_parts(feats, labels, n_parts_list, n_folds=5):
    """
    Run a quick stratified K-fold CV with Random Forest on each n_parts.
    Picks the n_parts that gives the highest mean CV accuracy.

    Why Random Forest? It is fast and representative; the goal here is
    only to rank n_parts, not to produce the final accuracy.

    Returns: (best_n, accuracy_table:pd.DataFrame)
    """
    print("\n  Searching for best TSBTC n_parts (RF proxy, {}-fold CV) ...".format(n_folds))
    skf  = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    rf   = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    rows = []

    for n in n_parts_list:
        X    = feats[n]
        accs = []
        for tr, te in skf.split(X, labels):
            m   = clone(rf).fit(X[tr], labels[tr])
            acc = accuracy_score(labels[te], m.predict(X[te]))
            accs.append(acc)
        mean_acc = float(np.mean(accs))
        rows.append({"n_parts": n, "feature_dim": 3 * n, "mean_cv_acc": mean_acc})
        print("    n_parts={:3d}  dim={:4d}  acc={:.2f}%".format(n, 3 * n, mean_acc * 100))

    df     = pd.DataFrame(rows).set_index("n_parts")
    best_n = int(df["mean_cv_acc"].idxmax())
    print("\n  Best n_parts = {}  (acc={:.2f}%)".format(best_n, df.loc[best_n, "mean_cv_acc"] * 100))
    return best_n, df


# ============================================================================
#  SECTION 3  -  DL Branch  (ResNet50 / VGG19 Feature Extraction)
# ============================================================================

class PathDataset(Dataset):
    """Minimal dataset that reads image paths and applies a transform."""

    def __init__(self, paths, transform):
        self.paths     = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image, ImageFile
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img), idx
        except Exception:
            # Return a black image on failure so the loader does not crash
            dummy = torch.zeros(3, 224, 224)
            return dummy, idx


def extract_dl_features(model, paths, model_name, device, batch_size=32):
    """
    Hook into the backbone's global average pool to get raw float activations.
    Shape returned: (N_images, 2048) for ResNet50.

    NOTE: we intentionally do NOT binarize here -- we need the full float
    information for the fusion to complement the TSBTC statistics.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    ds     = PathDataset(paths, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    total  = len(ds)

    # buffer defined BEFORE the hook so there is no forward-reference
    _buffer = []

    def hook_fn(module, input, output):
        out = output.detach().cpu()
        if out.dim() == 4:                   # (B, C, 1, 1) -> (B, C)
            out = out.squeeze(-1).squeeze(-1)
        _buffer.append(out.numpy())

    name_lower = model_name.lower()
    if "resnet" in name_lower:
        handle = model.avgpool.register_forward_hook(hook_fn)
    elif "vgg" in name_lower:
        handle = model.features[-1].register_forward_hook(hook_fn)
    else:
        raise ValueError("Unsupported DL model: {}".format(model_name))

    model.eval()
    processed = 0
    with torch.no_grad():
        for imgs, _ in loader:
            imgs       = imgs.to(device)
            model(imgs)
            processed += imgs.size(0)
            pct        = processed / total * 100
            print("    DL features: {}/{} ({:.1f}%)".format(processed, total, pct), end="\r")

    handle.remove()
    print()

    dl_features = np.concatenate(_buffer, axis=0)   # (N, 2048)
    return dl_features


# ============================================================================
#  SECTION 4  -  Classifiers for Meta-Classification
# ============================================================================

def get_meta_classifiers():
    """
    Return a dict of {name: sklearn_classifier} to evaluate on fused features.
    Reuses the same family structure from the ML paper for direct comparison.
    """
    return {
        # Tree family
        "Random Forest"          : RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        "Extra Trees"            : ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
        "Decision Tree"          : DecisionTreeClassifier(random_state=SEED),
        # Boosting family
        "Hist Gradient Boosting" : HistGradientBoostingClassifier(random_state=SEED),
        # Distance & Kernel
        "SVM (RBF)"              : SVC(kernel="rbf", probability=True, cache_size=1000, random_state=SEED),
        "Linear SVM"             : SVC(kernel="linear", probability=True, cache_size=1000, random_state=SEED),
        "KNN"                    : KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        # Probabilistic
        "Logistic Regression"    : LogisticRegression(max_iter=1000, random_state=SEED),
        "Gaussian Naive Bayes"   : GaussianNB(),
        "QDA"                    : QuadraticDiscriminantAnalysis(reg_param=0.1),
        # Stacking meta-ensemble
        "Stacking Ensemble"      : StackingClassifier(
            estimators=[
                ("rf",  RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)),
                ("hgb", HistGradientBoostingClassifier(random_state=SEED)),
                ("svm", SVC(kernel="rbf", probability=True, random_state=SEED)),
            ],
            final_estimator=LogisticRegression(max_iter=1000, random_state=SEED),
            cv=3,
        ),
    }


# ============================================================================
#  SECTION 5  -  Evaluation Utilities
# ============================================================================

def compute_metrics(y_true, y_pred, y_prob=None):
    """
    Returns dict with Accuracy, Precision, Recall, F1, ROC-AUC, FAR, FRR.
    Label convention: genuine = 1 (positive), spoof = 0 (negative)
    FAR = FP/(FP+TN) : spoof incorrectly accepted as genuine
    FRR = FN/(FN+TP) : genuine incorrectly rejected as spoof
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "Accuracy" : accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall"   : recall_score(y_true, y_pred, zero_division=0),
        "F1"       : f1_score(y_true, y_pred, zero_division=0),
        "FAR"      : fp / (fp + tn) if (fp + tn) else float("nan"),
        "FRR"      : fn / (fn + tp) if (fn + tp) else float("nan"),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }
    if y_prob is not None:
        try:
            metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
        except Exception:
            metrics["ROC-AUC"] = float("nan")
    return metrics


def cross_validate(X, y, classifiers, n_folds=5, tag=""):
    """
    Stratified K-fold CV over a dict of classifiers.
    Returns a dict {clf_name: metrics_dict} averaged (pooled) over folds.
    """
    skf     = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    results = {name: {"y_true": [], "y_pred": [], "y_prob": []}
               for name in classifiers}

    for fold_idx, (tr, te) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X[tr], X[te]
        y_tr, y_te = y[tr], y[te]
        print("  {} Fold {}/{} ...".format(tag, fold_idx, n_folds), end=" ", flush=True)
        t0 = time.time()

        for name, clf in classifiers.items():
            m     = clone(clf).fit(X_tr, y_tr)
            preds = m.predict(X_te)
            results[name]["y_true"].extend(y_te)
            results[name]["y_pred"].extend(preds)
            if hasattr(m, "predict_proba"):
                prob = m.predict_proba(X_te)[:, 1]
            elif hasattr(m, "decision_function"):
                prob = m.decision_function(X_te)
            else:
                prob = preds.astype(float)
            results[name]["y_prob"].extend(prob)

        print("done in {:.1f}s".format(time.time() - t0))

    aggregated = {}
    for name, data in results.items():
        aggregated[name] = compute_metrics(
            np.array(data["y_true"]),
            np.array(data["y_pred"]),
            np.array(data["y_prob"]),
        )
    return aggregated


# ============================================================================
#  SECTION 6  -  Reporting
# ============================================================================

def print_results_table(results_dict, title):
    """Pretty-print a dict of {model_name: metrics_dict}."""
    print("\n" + "=" * 90)
    print("  " + title)
    print("=" * 90)
    header = "{:<30} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}".format(
        "Model", "Acc%", "Prec%", "Rec%", "F1%", "AUC", "FAR%", "FRR%"
    )
    print(header)
    print("-" * 90)
    for name, m in sorted(results_dict.items(), key=lambda x: -x[1]["Accuracy"]):
        auc_val = m.get("ROC-AUC", float("nan"))
        auc = "{:7.2f}".format(auc_val * 100) if not np.isnan(auc_val) else "    N/A"
        far = "{:7.2f}".format(m["FAR"] * 100) if not np.isnan(m["FAR"]) else "    N/A"
        frr = "{:7.2f}".format(m["FRR"] * 100) if not np.isnan(m["FRR"]) else "    N/A"
        print(
            "{:<30} {:7.2f} {:7.2f} {:7.2f} {:7.2f} {} {} {}".format(
                name,
                m["Accuracy"]  * 100,
                m["Precision"] * 100,
                m["Recall"]    * 100,
                m["F1"]        * 100,
                auc, far, frr,
            )
        )
    print("=" * 90)


def save_excel(results_by_stage, out_path, best_n, n_acc_table):
    """
    Write a multi-sheet Excel:
      Sheet 1 - Fused Features results
      Sheet 2 - ML-only baseline results
      Sheet 3 - DL-only baseline results
      Sheet 4 - TSBTC n_parts accuracy sweep
      Sheet 5 - Comparison summary (best classifier per stage)
    """
    rows_fused = _metrics_to_df(results_by_stage.get("Fused",   {}), "Fused (ML+DL)")
    rows_ml    = _metrics_to_df(results_by_stage.get("ML_only", {}), "ML-only TSBTC")
    rows_dl    = _metrics_to_df(results_by_stage.get("DL_only", {}), "DL-only")

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        rows_fused.to_excel(writer, sheet_name="Fused_Results",    index=False)
        rows_ml   .to_excel(writer, sheet_name="ML_Only_Baseline", index=False)
        rows_dl   .to_excel(writer, sheet_name="DL_Only_Baseline", index=False)
        n_acc_table.reset_index().to_excel(writer, sheet_name="TSBTC_n_sweep", index=False)

        # Comparison: best model per stage
        summary_rows = []
        for stage, results in results_by_stage.items():
            if not results:
                continue
            best_name = max(results, key=lambda k: results[k]["Accuracy"])
            bm        = results[best_name]
            summary_rows.append({
                "Stage"       : stage,
                "Best Model"  : best_name,
                "Accuracy%"   : round(bm["Accuracy"]  * 100, 3),
                "F1%"         : round(bm["F1"]         * 100, 3),
                "ROC-AUC"     : round(bm.get("ROC-AUC", float("nan")), 4),
                "FAR%"        : round(bm["FAR"] * 100, 3),
                "FRR%"        : round(bm["FRR"] * 100, 3),
                "TSBTC_best_n": best_n,
            })
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="Comparison_Summary", index=False)

    print("\n[OK] Excel saved -> {}".format(out_path))


def _metrics_to_df(results, stage_label):
    rows = []
    for name, m in results.items():
        rows.append({
            "Stage"      : stage_label,
            "Classifier" : name,
            "Accuracy%"  : round(m["Accuracy"]  * 100, 3),
            "Precision%" : round(m["Precision"] * 100, 3),
            "Recall%"    : round(m["Recall"]    * 100, 3),
            "F1%"        : round(m["F1"]         * 100, 3),
            "ROC-AUC"    : round(m.get("ROC-AUC", float("nan")), 4),
            "FAR%"       : round(m["FAR"] * 100, 3),
            "FRR%"       : round(m["FRR"] * 100, 3),
            "TP": m["TP"], "TN": m["TN"], "FP": m["FP"], "FN": m["FN"],
        })
    return pd.DataFrame(rows)


# ============================================================================
#  SECTION 7  -  Main Pipeline
# ============================================================================

def main():
    # argument parser
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--raw_dir",        default="./raw",
                    help="Raw dataset dir containing ClientRaw/ and ImposterRaw/")
    ap.add_argument("--model_path",     default="./checkpoints/best_resnet50_nuaa.pth",
                    help="Path to trained DL checkpoint (.pth)")
    ap.add_argument("--model_name",     default="resnet50", choices=["resnet50", "vgg19"],
                    help="DL backbone architecture")
    ap.add_argument("--n_values",       default=",".join(map(str, N_PARTS)),
                    help="Comma-separated TSBTC n_parts values to sweep")
    ap.add_argument("--folds",          type=int, default=5,
                    help="Stratified K-fold splits")
    ap.add_argument("--batch_size",     type=int, default=32,
                    help="Batch size for DL feature extraction")
    ap.add_argument("--jobs",           type=int, default=-1,
                    help="Parallel workers for TSBTC extraction")
    ap.add_argument("--skip_baselines", action="store_true",
                    help="Skip standalone ML-only and DL-only CV (saves time)")
    ap.add_argument("--save_features",  default="",
                    help="If set, save fused feature matrix to this .npz path")
    ap.add_argument("--out_dir",        default="./fusion_results",
                    help="Directory for all output files")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    n_values = [int(v) for v in args.n_values.split(",")]

    print("=" * 70)
    print("  ML + DL Feature Fusion -- Face Anti-Spoofing (NUAA)")
    print("=" * 70)
    print("  Dataset      : {}".format(args.raw_dir))
    print("  DL Model     : {}  <-  {}".format(args.model_name.upper(), args.model_path))
    print("  TSBTC n sweep: {}".format(n_values))
    print("  CV Folds     : {}".format(args.folds))
    print("=" * 70)

    # Step 1: Load dataset
    print("\n[STEP 1/6] Loading dataset ...")
    paths, labels, subjects = load_dataset(args.raw_dir)
    print("  Total: {} images  |  Genuine={}  Spoof={}".format(
        len(paths), int(labels.sum()), int((labels == 0).sum())
    ))

    # Step 2: TSBTC -- extract features for all n_parts
    print("\n[STEP 2/6] Extracting TSBTC features (ML branch) ...")
    tsbtc_feats, valid_mask = build_tsbtc_features(paths, n_values, n_jobs=args.jobs)

    valid_paths  = [paths[i] for i in range(len(paths)) if valid_mask[i]]
    valid_labels = labels[valid_mask]
    valid_tsbtc  = {n: tsbtc_feats[n] for n in n_values}

    # Step 3: Find best n_parts from accuracy sweep
    print("\n[STEP 3/6] Finding best TSBTC n_parts via cross-validation ...")
    best_n, n_acc_table = find_best_n_parts(
        valid_tsbtc, valid_labels, n_values, n_folds=args.folds
    )

    # Grab TSBTC feature at best n and normalize by dividing by 255
    tsbtc_raw  = valid_tsbtc[best_n]          # shape (N, 3*best_n)
    tsbtc_norm = tsbtc_raw / 255.0            # -> [0.0, 1.0]
    print("  TSBTC feature shape (best_n={}): {}  [values {:.3f} - {:.3f}]".format(
        best_n, tsbtc_norm.shape, tsbtc_norm.min(), tsbtc_norm.max()
    ))

    # Step 4: DL feature extraction
    print("\n[STEP 4/6] Extracting DL features ({} avgpool) ...".format(args.model_name.upper()))
    if not os.path.exists(args.model_path):
        sys.exit(
            "[ERROR] Checkpoint not found: {}\n"
            "Train the DL model first with train.py or fast_train.py".format(args.model_path)
        )

    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("  Device: {}".format(device))

    dl_model = build_model(model_name=args.model_name, num_classes=2, pretrained=False)
    dl_model.load_state_dict(
        torch.load(args.model_path, map_location=device, weights_only=True)
    )
    dl_model = dl_model.to(device)

    dl_feats = extract_dl_features(
        dl_model, valid_paths, args.model_name, device, batch_size=args.batch_size
    )
    print("  DL feature shape: {}  [values {:.3f} - {:.3f}]".format(
        dl_feats.shape, dl_feats.min(), dl_feats.max()
    ))

    # Step 5: Feature Fusion (concatenate)
    print("\n[STEP 5/6] Fusing features ...")
    fused = np.concatenate([tsbtc_norm, dl_feats], axis=1)   # (N, 3*best_n + 2048)
    print("  TSBTC (norm) : {:>5} dims".format(tsbtc_norm.shape[1]))
    print("  DL (avgpool) : {:>5} dims".format(dl_feats.shape[1]))
    print("  Fused total  : {:>5} dims  ->  shape {}".format(fused.shape[1], fused.shape))

    if args.save_features:
        np.savez_compressed(
            args.save_features,
            fused=fused,
            tsbtc=tsbtc_norm,
            dl=dl_feats,
            labels=valid_labels,
            best_n=np.array([best_n]),
        )
        print("  Fused features saved -> {}".format(args.save_features))

    # Step 6: Cross-validate meta-classifiers
    print("\n[STEP 6/6] Cross-validating meta-classifiers ({}-fold) ...".format(args.folds))
    meta_clfs   = get_meta_classifiers()
    results_all = {}

    # 6a. Fused features
    print("\n  -- Fused (ML + DL) --")
    results_fused = cross_validate(
        fused, valid_labels, meta_clfs, n_folds=args.folds, tag="[FUSED]"
    )
    results_all["Fused"] = results_fused
    print_results_table(results_fused, "FUSED (TSBTC + DL) RESULTS")

    if not args.skip_baselines:
        # 6b. ML-only baseline
        print("\n  -- ML-only baseline (TSBTC at best_n={}, /255) --".format(best_n))
        results_ml = cross_validate(
            tsbtc_norm, valid_labels, meta_clfs, n_folds=args.folds, tag="[ML]  "
        )
        results_all["ML_only"] = results_ml
        print_results_table(results_ml, "ML-ONLY BASELINE (TSBTC n_parts={}, /255)".format(best_n))

        # 6c. DL-only baseline
        print("\n  -- DL-only baseline ({}) --".format(args.model_name.upper()))
        results_dl = cross_validate(
            dl_feats, valid_labels, meta_clfs, n_folds=args.folds, tag="[DL]  "
        )
        results_all["DL_only"] = results_dl
        print_results_table(results_dl, "DL-ONLY BASELINE ({} avgpool)".format(args.model_name.upper()))

        # Gain summary
        print("\n" + "=" * 70)
        print("  ACCURACY GAIN (Fused vs Baselines) -- best classifier per stage")
        print("=" * 70)
        best_fused = max(results_fused.values(), key=lambda m: m["Accuracy"])
        best_ml    = max(results_ml.values(),    key=lambda m: m["Accuracy"])
        best_dl    = max(results_dl.values(),    key=lambda m: m["Accuracy"])

        gain_ml = (best_fused["Accuracy"] - best_ml["Accuracy"]) * 100
        gain_dl = (best_fused["Accuracy"] - best_dl["Accuracy"]) * 100

        print("  Best Fused   : {:.3f}%".format(best_fused["Accuracy"] * 100))
        print("  Best ML-only : {:.3f}%   gain = {:+.3f}%".format(best_ml["Accuracy"] * 100, gain_ml))
        print("  Best DL-only : {:.3f}%   gain = {:+.3f}%".format(best_dl["Accuracy"] * 100, gain_dl))
        print("=" * 70)

    else:
        results_all["ML_only"] = {}
        results_all["DL_only"] = {}

    # Save Excel
    excel_path = os.path.join(args.out_dir, "fusion_results.xlsx")
    save_excel(results_all, excel_path, best_n, n_acc_table)

    print("\n[DONE] Feature Fusion pipeline complete.")
    print("  Results Excel -> {}".format(excel_path))


# ============================================================================
if __name__ == "__main__":
    main()
