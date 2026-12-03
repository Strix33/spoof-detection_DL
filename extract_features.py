"""
extract_features.py
-------------------
Extracts binary feature contribution vectors from the trained ResNet50/VGG19 model.

For each image, a feature vector is pulled from the backbone's global average pool layer.
Each feature dimension is binarized:
    1 -> feature contributed (activation > 0)
    0 -> feature did NOT contribute (activation = 0)

Output: Excel file with columns:
    image_path | label | label_name | split | f_0 | f_1 | ... | f_2047
"""

import os
import sys
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from dataset import NUAADataset, get_transforms
from model import build_model


def log(msg):
    """Print with immediate flush so logs appear in real time."""
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Feature Extraction via Forward Hook
# ---------------------------------------------------------------------------

def extract_features_with_hook(model, loader, device, model_name, split_name):
    """
    Registers a forward hook on the backbone's pooling layer to capture
    the raw 2048-dim feature vector before the classification head.
    """
    features_collected = []
    total = len(loader.dataset)

    def hook_fn(module, input, output):
        out = output.detach().cpu()
        if out.dim() == 4:
            out = out.squeeze(-1).squeeze(-1)  # (B, 2048, 1, 1) -> (B, 2048)
        features_collected.append(out.numpy())

    # Hook into avgpool (ResNet) or last pooling layer (VGG)
    if 'resnet' in model_name.lower():
        handle = model.avgpool.register_forward_hook(hook_fn)
    elif 'vgg' in model_name.lower():
        handle = model.features[-1].register_forward_hook(hook_fn)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model.eval()
    processed = 0
    with torch.no_grad():
        for batch_idx, (imgs, _) in enumerate(loader):
            imgs = imgs.to(device)
            model(imgs)
            processed += imgs.size(0)
            # Print progress every batch
            pct = processed / total * 100
            log(f"    [{split_name}] {processed}/{total} images processed ({pct:.1f}%)")

    handle.remove()
    return np.concatenate(features_collected, axis=0)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def generate_feature_contribution_excel(
    raw_dir='./raw',
    model_path='./checkpoints/best_resnet50_nuaa.pth',
    model_name='resnet50',
    batch_size=32,
    output_excel='./feature_contributions.xlsx'
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("=" * 60)
    log("  Feature Contribution Extractor")
    log("=" * 60)
    log(f"  Device     : {device}")
    log(f"  Model      : {model_name.upper()}")
    log(f"  Checkpoint : {model_path}")
    log(f"  Output     : {output_excel}")
    log("=" * 60)

    # --- Load Model ---
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {model_path}\n"
            "Train the model first using train.py or fast_train.py"
        )

    model = build_model(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    model = model.to(device)
    log("[OK] Model loaded successfully.\n")

    train_tf, test_tf = get_transforms(224)

    all_image_paths, all_labels, all_label_names, all_splits = [], [], [], []
    all_features = []

    for split, client_txt, imposter_txt, tf in [
        ('train', 'client_train_raw.txt', 'imposter_train_raw.txt', train_tf),
        ('test',  'client_test_raw.txt',  'imposter_test_raw.txt',  test_tf),
    ]:
        ds = NUAADataset(raw_dir, client_txt, imposter_txt, transform=tf)
        if len(ds) == 0:
            log(f"[!] No images for '{split}' split — skipping.")
            continue

        log(f"[{split.upper()}] {len(ds)} images  |  Real: {ds.labels.count(0)}  Spoof: {ds.labels.count(1)}")
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

        feats = extract_features_with_hook(model, loader, device, model_name, split.upper())
        log(f"[OK] {split.upper()} features shape: {feats.shape}\n")

        all_image_paths.extend(ds.image_paths)
        all_labels.extend(ds.labels)
        all_label_names.extend(['Real' if l == 0 else 'Spoof' for l in ds.labels])
        all_splits.extend([split] * len(ds))
        all_features.append(feats)

    # Stack
    all_features = np.concatenate(all_features, axis=0)
    n_samples, n_features = all_features.shape
    log(f"[OK] Combined: {n_samples} images x {n_features} features")

    # Binarize: 1 = active/contributed, 0 = silent
    log("[...] Binarizing (activation > 0 => 1, else => 0)...")
    binary = (all_features > 0).astype(np.int8)
    log(f"[OK] Avg contribution rate: {binary.mean()*100:.1f}%")

    # Build DataFrame
    log("[...] Building DataFrame...")
    feature_cols = [f'f_{i}' for i in range(n_features)]
    meta_df = pd.DataFrame({
        'image_path': all_image_paths,
        'label':      all_labels,
        'label_name': all_label_names,
        'split':      all_splits,
    })
    feat_df = pd.DataFrame(binary, columns=feature_cols, dtype=np.int8)
    df = pd.concat([meta_df, feat_df], axis=1)
    log(f"[OK] DataFrame: {df.shape[0]} rows x {df.shape[1]} columns")

    # Save to Excel
    log(f"[...] Saving Excel file... (may take 1-3 min)")
    df.to_excel(output_excel, index=False, engine='openpyxl')
    size_mb = os.path.getsize(output_excel) / (1024 * 1024)
    log(f"[OK] Saved: {output_excel}  ({size_mb:.1f} MB)")

    # Summary
    log("\n" + "=" * 60)
    log("  SUMMARY")
    log("=" * 60)
    log(f"  Real  avg contribution : {df[df['label']==0][feature_cols].values.mean()*100:.1f}%")
    log(f"  Spoof avg contribution : {df[df['label']==1][feature_cols].values.mean()*100:.1f}%")
    log(f"  Total samples          : {n_samples}")
    log(f"  Feature dimensions     : {n_features}")
    log(f"  Excel file             : {output_excel}")
    log("=" * 60)

    return df


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Extract binary feature contributions from trained CNN -> Excel"
    )
    parser.add_argument('--raw_dir',    type=str, default='./raw')
    parser.add_argument('--model_path', type=str, default='./checkpoints/best_resnet50_nuaa.pth')
    parser.add_argument('--model_name', type=str, default='resnet50', choices=['resnet50', 'vgg19'])
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--output',     type=str, default='./feature_contributions.xlsx')
    args = parser.parse_args()

    generate_feature_contribution_excel(
        raw_dir=args.raw_dir,
        model_path=args.model_path,
        model_name=args.model_name,
        batch_size=args.batch_size,
        output_excel=args.output
    )
