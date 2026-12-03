#!/usr/bin/env python3
"""
find_peak_n_parts.py
====================
Full TSBTC n_parts sweep with post-peak confirmation.

Pipeline:
  1. Sweep ALL planned n_parts (known + new)
  2. Find the peak
  3. After peak -> test 10 MORE values at random varying distances BEYOND
     the peak to confirm accuracy is truly declining (not still rising)
  4. Print a full sorted table in console
  5. Save Excel with all results

Known results (pre-seeded, not re-run):
  n=2:96.85  n=4:98.85  n=8:99.21  n=16:99.26  n=20:99.22
  n=24:99.25 n=32:99.30 n=40:99.23 n=48:99.30  n=56:99.26  n=64:99.25
"""

import os
import sys
import time
import warnings
import random

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
SEED       = 42
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
random.seed(SEED)

# ── Known results (seeded, skipped in sweep) ──────────────────────────────────
KNOWN = {
    2:  96.85, 4:  98.85, 8:  99.21, 16: 99.26,
    20: 99.22, 24: 99.25, 32: 99.30, 40: 99.23,
    48: 99.30, 56: 99.26, 64: 99.25,
}

# ── Full sweep list (includes user-requested 34,40,79,90 + fine grid) ─────────
SWEEP_N = sorted(set([
    # fine fill 32-64
    34, 36, 38, 42, 44, 46, 50, 55, 60, 70,
    # user picks
    79, 80, 90,
    # higher range
    100, 110, 120, 128, 150, 175, 200,
    # even higher
    225, 250, 275, 300,
]) - set(KNOWN.keys()))


# =============================================================================
def load_dataset(data_dir):
    paths, labels = [], []
    for root, _, files in os.walk(data_dir):
        parts = [p.lower() for p in os.path.normpath(root).split(os.sep)]
        if "clientraw" in parts:
            lbl = 1
        elif "imposterraw" in parts:
            lbl = 0
        else:
            continue
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(root, f))
                labels.append(lbl)
    if not paths:
        sys.exit("[ERROR] No images found in: {}".format(data_dir))
    order  = np.argsort(paths)
    paths  = [paths[i] for i in order]
    labels = np.array(labels)[order]
    return paths, labels


def tsbtc_single(path, n_list):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    rgb  = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pix  = np.sort(rgb.reshape(-1, 3), axis=0)
    out  = {}
    for n in n_list:
        chunks = np.array_split(pix, n, axis=0)
        means  = np.stack([c.mean(axis=0) for c in chunks])
        out[n] = means.T.reshape(-1)
    return out


def extract(paths, n_list, n_jobs=-1):
    results = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(tsbtc_single)(p, n_list) for p in paths
    )
    valid = np.array([r is not None for r in results])
    feats = {n: np.stack([r[n] for r in results if r is not None]) for n in n_list}
    return feats, valid


def cv_acc(X, y, n_folds=5):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    rf  = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED)
    accs = [accuracy_score(y[te], clone(rf).fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in skf.split(X, y)]
    return round(float(np.mean(accs)) * 100, 4)


def print_table(results, best_n, title="RESULTS SO FAR"):
    rows = sorted(results.items())
    print("\n" + "=" * 62)
    print("  {}".format(title))
    print("=" * 62)
    print("  {:>8}  {:>10}  {:>10}  {}".format("n_parts", "Dim(3xN)", "Acc%", ""))
    print("  " + "-" * 55)
    for n, acc in rows:
        tag = " <<< PEAK" if n == best_n else ""
        bar_len = int((acc - 96) / (100 - 96) * 20)
        bar = "#" * bar_len
        print("  {:>8}  {:>10}  {:>10.4f}  [{}]{}".format(
            n, 3*n, acc, bar, tag))
    print("=" * 62)


def save_excel(all_results, best_n, out_path):
    rows = []
    peak_acc = all_results[best_n]
    for n in sorted(all_results.keys()):
        acc = all_results[n]
        rows.append({
            "n_parts"       : n,
            "Feature_Dim"   : 3 * n,
            "Accuracy_%"    : acc,
            "Delta_vs_Peak" : round(acc - peak_acc, 4),
            "Is_Peak"       : (n == best_n),
            "Is_Known"      : (n in KNOWN),
        })
    df_all  = pd.DataFrame(rows)
    df_rank = df_all.sort_values("Accuracy_%", ascending=False).reset_index(drop=True)
    df_rank.insert(0, "Rank", range(1, len(df_rank)+1))

    df_summary = pd.DataFrame([
        {"Metric": "Absolute peak n_parts",     "Value": best_n},
        {"Metric": "Peak accuracy%",             "Value": peak_acc},
        {"Metric": "Peak feature dim (3xN)",     "Value": 3 * best_n},
        {"Metric": "Total n_parts evaluated",   "Value": len(all_results)},
        {"Metric": "Baseline peak (n=32/48)",   "Value": 99.30},
        {"Metric": "Improvement over baseline", "Value": round(peak_acc - 99.30, 4)},
    ])

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df_all    .to_excel(writer, sheet_name="All_Results",   index=False)
        df_rank   .to_excel(writer, sheet_name="Ranked",        index=False)
        df_summary.to_excel(writer, sheet_name="Summary",       index=False)
    print("\n[OK] Excel -> {}".format(out_path))


# =============================================================================
def main():
    RAW_DIR  = "./raw"
    FOLDS    = 5
    N_JOBS   = -1
    OUT_PATH = "./fusion_results/peak_n_parts_sweep.xlsx"
    POST_PEAK_EXTRA = 10   # test this many extra values beyond the peak

    print("=" * 62)
    print("  TSBTC Full Sweep + Post-Peak Confirmation")
    print("=" * 62)
    print("  Seeded known values : {}".format(len(KNOWN)))
    print("  New values to sweep : {}".format(len(SWEEP_N)))
    print("  Post-peak extras    : {}".format(POST_PEAK_EXTRA))
    print("=" * 62)

    # ── Load dataset ──────────────────────────────────────────────────────────
    print("\n[1/3] Loading dataset ...")
    paths, labels = load_dataset(RAW_DIR)
    print("      {} images | Genuine={} Spoof={}".format(
        len(paths), int(labels.sum()), int((labels==0).sum())))

    # ── Phase 1: sweep all planned values ────────────────────────────────────
    print("\n[2/3] Sweeping {} new n_parts values ...".format(len(SWEEP_N)))
    print("      (Known {} values are pre-seeded, skipped)\n".format(len(KNOWN)))

    all_results = dict(KNOWN)
    current_best_acc = max(KNOWN.values())
    current_best_n   = max(KNOWN, key=KNOWN.get)

    for i, n in enumerate(SWEEP_N, 1):
        t0 = time.time()
        print("  [{:>2}/{}] n={:<4} dim={:<6}".format(i, len(SWEEP_N), n, 3*n), end=" ", flush=True)
        feats, valid = extract(paths, [n], n_jobs=N_JOBS)
        acc = cv_acc(feats[n], labels[valid], n_folds=FOLDS)
        elapsed = time.time() - t0

        if acc > current_best_acc:
            tag = " *** NEW BEST ***"
            current_best_acc = acc
            current_best_n   = n
        elif abs(acc - current_best_acc) < 0.005:
            tag = " ~ tied"
        else:
            tag = ""

        print("acc={:.4f}%  ({:.0f}s){}".format(acc, elapsed, tag))
        all_results[n] = acc

    # ── Find absolute peak after phase 1 ─────────────────────────────────────
    peak_n   = max(all_results, key=all_results.get)
    peak_acc = all_results[peak_n]

    print_table(all_results, peak_n, title="PHASE 1 COMPLETE - ALL RESULTS")
    print("\n  >> Peak found: n={} acc={:.4f}%".format(peak_n, peak_acc))

    # ── Phase 2: 10 more values beyond peak at random varying jumps ──────────
    print("\n[3/3] Post-peak confirmation: testing {} more values beyond n={} ...".format(
        POST_PEAK_EXTRA, peak_n))

    # Generate 10 values beyond peak_n at random jumps (10 to 80 each step)
    tested    = set(all_results.keys())
    extra_ns  = []
    cursor    = peak_n
    for _ in range(POST_PEAK_EXTRA):
        jump   = random.randint(10, 80)
        cursor = cursor + jump
        while cursor in tested:
            cursor += 1
        extra_ns.append(cursor)
        tested.add(cursor)

    print("  Extra n_parts to test: {}\n".format(extra_ns))

    for i, n in enumerate(extra_ns, 1):
        t0 = time.time()
        print("  [POST {}/{}] n={:<4} dim={:<6}".format(i, POST_PEAK_EXTRA, n, 3*n),
              end=" ", flush=True)
        feats, valid = extract(paths, [n], n_jobs=N_JOBS)
        acc = cv_acc(feats[n], labels[valid], n_folds=FOLDS)
        elapsed = time.time() - t0

        if acc > peak_acc:
            tag = " *** NEW BEST - STILL RISING! ***"
            peak_acc = acc
            peak_n   = n
        elif abs(acc - peak_acc) < 0.005:
            tag = " ~ still near peak"
        else:
            diff = acc - peak_acc
            tag  = " ({:.4f}% below peak)".format(diff)

        print("acc={:.4f}%  ({:.0f}s){}".format(acc, elapsed, tag))
        all_results[n] = acc

    # ── Final full table ──────────────────────────────────────────────────────
    print_table(all_results, peak_n, title="FINAL COMPLETE TABLE")

    final_peak_n   = max(all_results, key=all_results.get)
    final_peak_acc = all_results[final_peak_n]

    print("\n" + "=" * 62)
    print("  CONCLUSION")
    print("=" * 62)
    print("  Absolute peak n_parts = {}".format(final_peak_n))
    print("  Peak accuracy         = {:.4f}%".format(final_peak_acc))
    print("  Feature dim (3xN)     = {}".format(3 * final_peak_n))
    print("  vs baseline (n=32)    = {:+.4f}%".format(final_peak_acc - 99.30))

    # Check if accuracy was still rising at the end
    post_accs = [all_results[n] for n in extra_ns]
    if post_accs[-1] > post_accs[0]:
        verdict = "STILL RISING - may need to go higher!"
    elif max(post_accs) > final_peak_acc - 0.01:
        verdict = "PLATEAU - accuracy is flat near peak"
    else:
        verdict = "CONFIRMED DECLINE - peak is definitive"
    print("  Post-peak trend       : {}".format(verdict))
    print("=" * 62)

    save_excel(all_results, final_peak_n, OUT_PATH)
    print("\n[DONE]")


if __name__ == "__main__":
    main()
