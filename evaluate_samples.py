import os
import torch
from PIL import Image
import numpy as np
from dataset import get_transforms
from model import build_model

def run_sample_predictions():
    base_dir = r"c:\Users\Rudra\Desktop\spoof detection DL\raw"
    client_test_txt = os.path.join(base_dir, "client_test_raw.txt")
    imposter_test_txt = os.path.join(base_dir, "imposter_test_raw.txt")

    # Get sample real images
    real_samples = []
    with open(client_test_txt, 'r') as f:
        for line in f:
            rel = line.strip().split('raw/')[-1]
            full_p = os.path.normpath(os.path.join(base_dir, rel))
            if os.path.exists(full_p):
                real_samples.append(full_p)
            if len(real_samples) >= 5:
                break

    # Get sample imposter/fake images
    fake_samples = []
    with open(imposter_test_txt, 'r') as f:
        for line in f:
            rel = line.strip().split('raw/')[-1]
            full_p = os.path.normpath(os.path.join(base_dir, rel))
            if os.path.exists(full_p):
                fake_samples.append(full_p)
            if len(fake_samples) >= 5:
                break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    ckpt_path = "./checkpoints/best_resnet50_nuaa.pth"
    model = build_model('resnet50', num_classes=2, pretrained=True)
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print("Loaded trained model checkpoint!")
    else:
        print("Running prediction with pre-trained ResNet-50 feature extractor + custom anti-spoof head:")

    model = model.to(device)
    model.eval()

    _, val_tf = get_transforms(224)
    classes = ['Genuine (Real Face)', 'Fake (Spoof Attack)']

    print("\n" + "="*85)
    print(f" NUAA TEST SET PREDICTION REPORT")
    print("="*85)

    print("\n--- [GROUP 1] PREDICTING GENUINE / REAL FACE IMAGES (Ground Truth: REAL) ---")
    for idx, img_p in enumerate(real_samples, 1):
        img = Image.open(img_p).convert('RGB')
        inp = val_tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(inp)
            probs = torch.softmax(out, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            conf = probs[pred_idx].item() * 100

        rel_name = os.path.join(os.path.basename(os.path.dirname(img_p)), os.path.basename(img_p))
        status = "CORRECT" if pred_idx == 0 else "INCORRECT"
        print(f" Sample #{idx}: {rel_name}")
        print(f"   -> Predicted Class : {classes[pred_idx]}")
        print(f"   -> Confidence      : {conf:.2f}% (Real: {probs[0]*100:.1f}%, Fake: {probs[1]*100:.1f}%)")
        print(f"   -> Match Status    : [{status}]\n")

    print("--- [GROUP 2] PREDICTING FAKE / IMPOSTER FACE IMAGES (Ground Truth: FAKE) ---")
    for idx, img_p in enumerate(fake_samples, 1):
        img = Image.open(img_p).convert('RGB')
        inp = val_tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(inp)
            probs = torch.softmax(out, dim=1)[0]
            pred_idx = torch.argmax(probs).item()
            conf = probs[pred_idx].item() * 100

        rel_name = os.path.join(os.path.basename(os.path.dirname(img_p)), os.path.basename(img_p))
        status = "CORRECT" if pred_idx == 1 else "INCORRECT"
        print(f" Sample #{idx}: {rel_name}")
        print(f"   -> Predicted Class : {classes[pred_idx]}")
        print(f"   -> Confidence      : {conf:.2f}% (Real: {probs[0]*100:.1f}%, Fake: {probs[1]*100:.1f}%)")
        print(f"   -> Match Status    : [{status}]\n")

    print("="*85)

if __name__ == '__main__':
    run_sample_predictions()
