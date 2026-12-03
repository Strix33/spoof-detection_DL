#!/usr/bin/env python3
"""
dl_feature_contribution.py
==========================
Extracts the 2048-dim DL avgpool features from the trained ResNet50 / VGG19
checkpoint and analyses HOW MUCH each feature dimension contributes to
face anti-spoofing classification.

Output Excel  ->  ./fusion_results/dl_feature_contribution.xlsx
  Sheet 1 - Feature_Matrix      : raw 2048-dim activations for every image
  Sheet 2 - Feature_Importance  : all 2048 dims ranked by RF importance
  Sheet 3 - Top50_Features      : statistics for the top-50 contributing dims
  Sheet 4 - Class_Mean_Activ    : mean activation per dim for Genuine vs Spoof
  Sheet 5 - Summary             : overall metrics card

Usage:
    python dl_feature_contribution.py
    python dl_feature_contribution.py --model_name vgg19 --model_path ./checkpoints/best_vgg19_nuaa.pth
    python dl_feature_contribution.py --top_n 100
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model

warnings.filterwarnings("ignore")

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SEED       = 42


# ─────────────────────────────────────────────
#  Dataset helpers
# ─────────────────────────────────────────────

def load_dataset(data_dir):
    paths, labels = [], []
    for root, _, files in os.walk(data_dir):
        parts = [p.lower() for p in os.path.normpath(root).split(os.sep)]
        if "clientraw" in parts:
            lbl = 1        # genuine
        elif "imposterraw" in parts:
            lbl = 0        # spoof
        else:
            continue
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(root, f))
                labels.append(lbl)

    if not paths:
        sys.exit("[ERROR] No images found in: {}".format(data_dir))

    order  = np.argsort(paths)
    paths  = [paths[i]  for i in order]
    labels = np.array(labels)[order]
    print("  Loaded {} images  |  Genuine={}  Spoof={}".format(
        len(paths), int(labels.sum()), int((labels == 0).sum())
    ))
    return paths, labels


class PathDataset(Dataset):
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
            return torch.zeros(3, 224, 224), idx


# ─────────────────────────────────────────────
#  DL feature extraction
# ─────────────────────────────────────────────

def extract_dl_features(model, paths, model_name, device, batch_size=32):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    ds     = PathDataset(paths, transform)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    total  = len(ds)

    buffer = []

    def hook_fn(module, input, output):
        out = output.detach().cpu()
        if out.dim() == 4:
            out = out.squeeze(-1).squeeze(-1)
        buffer.append(out.numpy())

    name_lower = model_name.lower()
    if "resnet" in name_lower:
        handle = model.avgpool.register_forward_hook(hook_fn)
    elif "vgg" in name_lower:
        handle = model.features[-1].register_forward_hook(hook_fn)
    else:
        raise ValueError("Unsupported model: {}".format(model_name))

    model.eval()
    processed = 0
    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            model(imgs)
            processed += imgs.size(0)
            print("    Extracting DL features: {}/{} ({:.1f}%)".format(
                processed, total, processed / total * 100), end="\r")

    handle.remove()
    print()
    return np.concatenate(buffer, axis=0)   # (N, 2048)


# ─────────────────────────────────────────────
#  Feature importance via Random Forest
# ─────────────────────────────────────────────

def compute_feature_importance(X, y, n_estimators=300):
    print("\n  Training Random Forest on DL features to compute importances ...")
    t0  = time.time()
    rf  = RandomForestClassifier(n_estimators=n_estimators, n_jobs=-1, random_state=SEED)
    rf.fit(X, y)

    cv_scores = cross_val_score(
        rf, X, y,
        cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
        scoring="accuracy", n_jobs=-1
    )
    print("  RF CV accuracy: {:.3f}% +/- {:.3f}%  (in {:.1f}s)".format(
        cv_scores.mean() * 100, cv_scores.std() * 100, time.time() - t0))

    importances = rf.feature_importances_        # shape (2048,)
    return importances, cv_scores


# ─────────────────────────────────────────────
#  Excel builder
# ─────────────────────────────────────────────

def build_excel(X, labels, importances, cv_scores, top_n, out_path, model_name):
    n_samples, n_dims = X.shape
    dim_names = ["DL_dim_{:04d}".format(i) for i in range(n_dims)]

    print("\n  Building Excel sheets ...")

    # ── Sheet 1: Feature Matrix (samples x dims) ──────────────────────────
    MAX_ROWS = 5000
    if n_samples > MAX_ROWS:
        print("  [Note] Saving first {} of {} rows for Feature_Matrix sheet.".format(
            MAX_ROWS, n_samples))
        X_save      = X[:MAX_ROWS]
        labels_save = labels[:MAX_ROWS]
    else:
        X_save      = X
        labels_save = labels

    df_matrix = pd.DataFrame(X_save, columns=dim_names)
    df_matrix.insert(0, "Sample_Index", np.arange(len(X_save)))
    df_matrix.insert(1, "Label",        labels_save)
    df_matrix.insert(2, "Class",        ["Genuine" if l == 1 else "Spoof" for l in labels_save])

    # ── Sheet 2: Feature Importance (all dims ranked) ─────────────────────
    rank       = np.argsort(importances)[::-1]
    cumulative = np.cumsum(importances[rank])

    df_importance = pd.DataFrame({
        "Rank"          : np.arange(1, n_dims + 1),
        "Dim_Index"     : rank,
        "Dim_Name"      : [dim_names[i] for i in rank],
        "Importance"    : importances[rank],
        "Importance_%"  : importances[rank] * 100,
        "Cumulative_%"  : cumulative * 100,
    })

    # ── Sheet 3: Top-N Features with statistics ────────────────────────────
    top_idx      = rank[:top_n]
    genuine_mask = labels == 1
    spoof_mask   = labels == 0

    top_rows = []
    for r, idx in enumerate(top_idx, 1):
        col        = X[:, idx]
        gen_vals   = col[genuine_mask]
        spoof_vals = col[spoof_mask]
        top_rows.append({
            "Rank"             : r,
            "Dim_Index"        : idx,
            "Dim_Name"         : dim_names[idx],
            "Importance_%"     : round(importances[idx] * 100, 5),
            "Cumulative_%"     : round(float(np.sum(importances[rank[:r]]) * 100), 3),
            "Mean_Genuine"     : round(float(gen_vals.mean()),   5),
            "Mean_Spoof"       : round(float(spoof_vals.mean()), 5),
            "Diff_Gen_Spoof"   : round(float(gen_vals.mean() - spoof_vals.mean()), 5),
            "Std_Genuine"      : round(float(gen_vals.std()),    5),
            "Std_Spoof"        : round(float(spoof_vals.std()),  5),
            "Min_Overall"      : round(float(col.min()),  5),
            "Max_Overall"      : round(float(col.max()),  5),
            "Overall_Mean"     : round(float(col.mean()), 5),
            "Overall_Std"      : round(float(col.std()),  5),
        })
    df_top = pd.DataFrame(top_rows)

    # ── Sheet 4: Per-class mean activation for all dims ───────────────────
    gen_means   = X[genuine_mask].mean(axis=0)
    spoof_means = X[spoof_mask].mean(axis=0)
    gen_stds    = X[genuine_mask].std(axis=0)
    spoof_stds  = X[spoof_mask].std(axis=0)

    df_class = pd.DataFrame({
        "Dim_Index"        : np.arange(n_dims),
        "Dim_Name"         : dim_names,
        "Importance_%"     : importances * 100,
        "Mean_Genuine"     : gen_means,
        "Mean_Spoof"       : spoof_means,
        "Diff_Gen_Spoof"   : gen_means - spoof_means,
        "Std_Genuine"      : gen_stds,
        "Std_Spoof"        : spoof_stds,
    }).round(5)

    # ── Sheet 5: Summary card ─────────────────────────────────────────────
    summary_rows = [
        {"Metric": "Model",                        "Value": model_name.upper()},
        {"Metric": "Total samples",                "Value": n_samples},
        {"Metric": "Genuine samples",              "Value": int(genuine_mask.sum())},
        {"Metric": "Spoof samples",                "Value": int(spoof_mask.sum())},
        {"Metric": "DL feature dimensions",        "Value": n_dims},
        {"Metric": "RF CV accuracy (mean%)",       "Value": round(cv_scores.mean() * 100, 3)},
        {"Metric": "RF CV accuracy (std%)",        "Value": round(cv_scores.std()  * 100, 3)},
        {"Metric": "Top-1 contributing dim",       "Value": dim_names[rank[0]]},
        {"Metric": "Top-1 importance%",            "Value": round(importances[rank[0]] * 100, 4)},
        {"Metric": "Dims needed for 50% imp",      "Value": int(np.searchsorted(cumulative, 0.50) + 1)},
        {"Metric": "Dims needed for 80% imp",      "Value": int(np.searchsorted(cumulative, 0.80) + 1)},
        {"Metric": "Dims needed for 95% imp",      "Value": int(np.searchsorted(cumulative, 0.95) + 1)},
    ]
    df_summary = pd.DataFrame(summary_rows)

    # ── Write Excel ───────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_matrix    .to_excel(writer, sheet_name="Feature_Matrix",                index=False)
        df_importance.to_excel(writer, sheet_name="Feature_Importance",            index=False)
        df_top       .to_excel(writer, sheet_name="Top{}_Features".format(top_n),  index=False)
        df_class     .to_excel(writer, sheet_name="Class_Mean_Activ",              index=False)
        df_summary   .to_excel(writer, sheet_name="Summary",                       index=False)

    print("\n[OK] Excel saved -> {}".format(out_path))
    return df_importance


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir",    default="./raw",
                    help="Dataset folder (ClientRaw / ImposterRaw inside)")
    ap.add_argument("--model_path", default="./checkpoints/best_resnet50_nuaa.pth",
                    help="Path to trained DL checkpoint (.pth)")
    ap.add_argument("--model_name", default="resnet50", choices=["resnet50", "vgg19"],
                    help="DL backbone architecture")
    ap.add_argument("--batch_size", type=int, default=32,
                    help="Batch size for DL feature extraction")
    ap.add_argument("--top_n",      type=int, default=50,
                    help="How many top contributing dims to detail in Sheet 3")
    ap.add_argument("--out_dir",    default="./fusion_results",
                    help="Output directory")
    args = ap.parse_args()

    out_path = os.path.join(args.out_dir, "dl_feature_contribution.xlsx")

    print("=" * 65)
    print("  DL Feature Contribution Analysis")
    print("=" * 65)
    print("  Model      : {}  <-  {}".format(args.model_name.upper(), args.model_path))
    print("  Dataset    : {}".format(args.raw_dir))
    print("  Top-N dims : {}".format(args.top_n))
    print("  Output     : {}".format(out_path))
    print("=" * 65)

    # Step 1: Load dataset
    print("\n[STEP 1/4] Loading dataset ...")
    paths, labels = load_dataset(args.raw_dir)

    # Step 2: Load model
    print("\n[STEP 2/4] Loading DL model ...")
    if not os.path.exists(args.model_path):
        sys.exit("[ERROR] Checkpoint not found: {}\nTrain the DL model first.".format(args.model_path))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("  Device: {}".format(device))
    model  = build_model(model_name=args.model_name, num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(args.model_path, map_location=device, weights_only=True))
    model  = model.to(device)

    # Step 3: Extract features
    print("\n[STEP 3/4] Extracting {} avgpool features ...".format(args.model_name.upper()))
    t0 = time.time()
    X  = extract_dl_features(model, paths, args.model_name, device, args.batch_size)
    print("  Feature matrix shape: {}  in {:.1f}s".format(X.shape, time.time() - t0))

    # Step 4: Compute importance & save Excel
    print("\n[STEP 4/4] Computing feature importance & saving Excel ...")
    importances, cv_scores = compute_feature_importance(X, labels)
    build_excel(X, labels, importances, cv_scores,
                top_n=args.top_n, out_path=out_path,
                model_name=args.model_name)

    # Quick summary printout
    rank  = np.argsort(importances)[::-1]
    print("\n  Top-10 most contributing DL feature dims:")
    print("  {:>5}  {:>12}  {:>10}  {:>14}".format("Rank", "Dim", "Imp%", "Cumulative%"))
    print("  " + "-" * 46)
    cumul = 0.0
    for r, idx in enumerate(rank[:10], 1):
        cumul += importances[idx] * 100
        print("  {:>5}  {:>12}  {:>10.5f}  {:>14.3f}".format(
            r, "DL_dim_{:04d}".format(idx), importances[idx] * 100, cumul))

    print("\n[DONE]  Excel -> {}".format(out_path))


if __name__ == "__main__":
    main()
