# predict.py — Command Reference

## Main Syntax

```bash
python predict.py --image <path_to_image> [--model_path <path_to_checkpoint>] [--model_name <resnet50|vgg19>]
```

---

## Arguments

| Argument | Required | Default | Choices |
|---|---|---|---|
| `--image` | ✅ Yes | — | Any valid image path |
| `--model_path` | ❌ No | `./checkpoints/best_resnet50_nuaa.pth` | Any `.pth` file |
| `--model_name` | ❌ No | `resnet50` | `resnet50`, `vgg19` |

---

## Sample Commands (Using Real Images from Your Dataset)

### 1. Predict a Real (Client) face — subject 0001
```bash
python predict.py --image "./raw/ClientRaw/0001/0001_00_00_01_0.jpg"
```

### 2. Predict a Spoof (Imposter) face — subject 0001
```bash
python predict.py --image "./raw/ImposterRaw/0001/0001_00_00_01_0.jpg"
```

### 3. Predict a different real face (subject 0002) with explicit checkpoint
```bash
python predict.py --image "./raw/ClientRaw/0002/0002_00_00_01_0.jpg" --model_path "./checkpoints/best_resnet50_nuaa.pth" --model_name resnet50
```

### 4. Predict a spoof face using VGG19 model
```bash
python predict.py --image "./raw/ImposterRaw/0002/0002_00_00_01_0.jpg" --model_path "./checkpoints/best_vgg19_nuaa.pth" --model_name vgg19
```

> **Note:** Run all commands from inside the project folder:
> `cd "C:\Users\Rudra\Desktop\spoof detection DL"`

---

## Expected Output

```
==================================================
 Image Path: ./raw/ClientRaw/0001/0001_00_00_01_0.jpg
 Prediction: Real (Genuine Face)
 Confidence: 97.43%
 Probability breakdown -> Real: 97.43%, Spoof: 2.57%
==================================================
```

---

---

# feature_fusion.py — Command Reference

## What it does
Fuses TSBTC (ML) features + ResNet50/VGG19 (DL) avgpool features,
then trains and evaluates meta-classifiers with Stratified K-Fold CV.

## Main Syntax
```bash
python feature_fusion.py [OPTIONS]
```

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--raw_dir` | `./raw` | Dataset folder (ClientRaw / ImposterRaw inside) |
| `--model_path` | `./checkpoints/best_resnet50_nuaa.pth` | DL checkpoint |
| `--model_name` | `resnet50` | `resnet50` or `vgg19` |
| `--n_values` | `2,4,8,16,20,24,32,40,48,56,64` | TSBTC n_parts to sweep |
| `--folds` | `5` | Stratified K-Fold splits |
| `--batch_size` | `32` | DL feature extraction batch size |
| `--jobs` | `-1` | Parallel workers for TSBTC (−1 = all cores) |
| `--skip_baselines` | off | Skip ML-only and DL-only comparison |
| `--save_features` | `` | Save fused matrix to .npz (optional) |
| `--out_dir` | `./fusion_results` | Output directory for Excel + logs |

## Sample Commands

### 1. Full run (ResNet50, all n_parts, 5-fold CV + baselines)
```bash
python feature_fusion.py
```

### 2. Quick smoke test (3 n_parts, 3 folds, no baselines)
```bash
python feature_fusion.py --n_values 8,32,64 --folds 3 --skip_baselines
```

### 3. VGG19 checkpoint
```bash
python feature_fusion.py --model_path ./checkpoints/best_vgg19_nuaa.pth --model_name vgg19
```

### 4. Full run + save fused features to disk
```bash
python feature_fusion.py --save_features ./fusion_results/fused_features.npz
```

### 5. Custom dataset path + 10-fold CV (paper protocol)
```bash
python feature_fusion.py --raw_dir ./raw --folds 10
```

## Expected Output (sample)
```
======================================================================
  ML + DL Feature Fusion -- Face Anti-Spoofing (NUAA)
======================================================================
[STEP 1/6] Loading dataset ...
[STEP 2/6] Extracting TSBTC features (ML branch) ...
[STEP 3/6] Finding best TSBTC n_parts ...
  Best n_parts = 64  (acc=97.21%)
[STEP 4/6] Extracting DL features (RESNET50 avgpool) ...
[STEP 5/6] Fusing features ...
  TSBTC (norm) :   192 dims
  DL (avgpool) :  2048 dims
  Fused total  :  2240 dims
[STEP 6/6] Cross-validating meta-classifiers (5-fold) ...

==========================================================================================
  FUSED (TSBTC + DL) RESULTS
==========================================================================================
Model                             Acc%    Prec%    Rec%     F1%     AUC    FAR%    FRR%
------------------------------------------------------------------------------------------
Stacking Ensemble              98.750   98.910   98.620   98.760   0.989    0.890    1.380
Random Forest                  98.420   98.530   98.320   98.420   0.985    ...      ...
```
