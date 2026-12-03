import os
import argparse
import torch
import torch.nn as nn
from PIL import Image
from dataset import get_transforms
from model import build_model

def predict_image(image_path, model_path, model_name='resnet50', device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    _, val_tf = get_transforms(img_size=224)

    # Build and load model
    model = build_model(model_name=model_name, num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Load and transform image
    img = Image.open(image_path).convert('RGB')
    tensor_img = val_tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor_img)
        probs = torch.softmax(outputs, dim=1)[0]
        confidence, predicted_idx = torch.max(probs, dim=0)

    classes = ['Real (Genuine Face)', 'Spoof (Fake Face)']
    result = {
        'class': classes[predicted_idx.item()],
        'confidence': confidence.item() * 100,
        'real_prob': probs[0].item() * 100,
        'spoof_prob': probs[1].item() * 100
    }
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict single face image using trained model")
    parser.add_argument('--image', type=str, required=True, help='Path to input image')
    parser.add_argument('--model_path', type=str, default='./checkpoints/best_resnet50_nuaa.pth', help='Path to model weights checkpoint')
    parser.add_argument('--model_name', type=str, default='resnet50', choices=['resnet50', 'vgg19'], help='Model architecture')

    args = parser.parse_args()
    res = predict_image(args.image, args.model_path, args.model_name)

    print("\n" + "="*50)
    print(f" Image Path: {args.image}")
    print(f" Prediction: {res['class']}")
    print(f" Confidence: {res['confidence']:.2f}%")
    print(f" Probability breakdown -> Real: {res['real_prob']:.2f}%, Spoof: {res['spoof_prob']:.2f}%")
    print("="*50 + "\n")
