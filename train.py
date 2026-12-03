import os
import time
import copy
import argparse
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, confusion_matrix, classification_report
)

from dataset import create_dataloaders
from model import build_model, unfreeze_layers

def evaluate_model(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    total_samples = len(dataloader.dataset)
    epoch_loss = running_loss / total_samples
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='binary', zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = 0.0

    cm = confusion_matrix(all_labels, all_preds)
    
    # Calculate False Acceptance Rate (FAR) and False Rejection Rate (FRR)
    # Class 0 = Real, Class 1 = Spoof
    # TN: Real classified as Real, FP: Real classified as Spoof
    # FN: Spoof classified as Real, TP: Spoof classified as Spoof
    TN, FP, FN, TP = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    far = FP / (FP + TN) if (FP + TN) > 0 else 0.0 # Real incorrectly classified as Spoof (or vice versa depending on definition)
    frr = FN / (FN + TP) if (FN + TP) > 0 else 0.0

    metrics = {
        'loss': epoch_loss,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'far': far,
        'frr': frr,
        'cm': cm,
        'labels': all_labels,
        'preds': all_preds,
        'probs': all_probs
    }
    return metrics

def train_fine_tune(model_name='resnet50', raw_dir='./raw', batch_size=32,
                    stage1_epochs=3, stage2_epochs=7, lr_stage1=1e-3, lr_stage2=1e-4,
                    save_dir='./checkpoints'):
    
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==================================================")
    print(f" Using Device: {device}")
    print(f" Model Architecture: {model_name.upper()}")
    print(f"==================================================")

    # 1. Dataloaders
    print("\n[1/4] Loading NUAA Dataset...")
    train_loader, test_loader, train_dataset, test_dataset = create_dataloaders(
        raw_dir=raw_dir, batch_size=batch_size, img_size=224
    )
    print(f" -> Training samples: {len(train_dataset)} (Real: {train_dataset.labels.count(0)}, Spoof: {train_dataset.labels.count(1)})")
    print(f" -> Test samples: {len(test_dataset)} (Real: {test_dataset.labels.count(0)}, Spoof: {test_dataset.labels.count(1)})")

    # 2. Build Model
    print(f"\n[2/4] Initializing Pretrained {model_name.upper()} Model...")
    model = build_model(model_name=model_name, num_classes=2, pretrained=True, freeze_backbone=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': [], 'test_f1': [], 'test_auc': []}

    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    save_path = os.path.join(save_dir, f"best_{model_name}_nuaa.pth")

    # ==================================================
    # STAGE 1: Warmup Classifier Head (Backbone Frozen)
    # ==================================================
    print(f"\n--- STAGE 1: Classifier Warmup ({stage1_epochs} Epochs, Backbone Frozen, LR={lr_stage1}) ---")
    optimizer_s1 = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr_stage1, weight_decay=1e-4)

    for epoch in range(1, stage1_epochs + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer_s1.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_s1.step()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * images.size(0)
            running_corrects += torch.sum(preds == labels.data).item()

        train_loss = running_loss / len(train_dataset)
        train_acc = running_corrects / len(train_dataset)

        test_metrics = evaluate_model(model, test_loader, criterion, device)
        elapsed = time.time() - start_time

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_metrics['loss'])
        history['test_acc'].append(test_metrics['accuracy'])
        history['test_f1'].append(test_metrics['f1'])
        history['test_auc'].append(test_metrics['auc'])

        print(f"Epoch [{epoch}/{stage1_epochs}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
              f"Test Loss: {test_metrics['loss']:.4f} Acc: {test_metrics['accuracy']*100:.2f}% "
              f"F1: {test_metrics['f1']:.4f} AUC: {test_metrics['auc']:.4f}")

        if test_metrics['accuracy'] > best_acc:
            best_acc = test_metrics['accuracy']
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path)

    # ==================================================
    # STAGE 2: Full Network Fine-Tuning (End-to-End)
    # ==================================================
    print(f"\n--- STAGE 2: End-to-End Fine-Tuning ({stage2_epochs} Epochs, Unfrozen Backbone, LR={lr_stage2}) ---")
    unfreeze_layers(model)
    optimizer_s2 = optim.AdamW(model.parameters(), lr=lr_stage2, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer_s2, T_max=stage2_epochs, eta_min=1e-6)

    for epoch in range(1, stage2_epochs + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        running_corrects = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer_s2.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_s2.step()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * images.size(0)
            running_corrects += torch.sum(preds == labels.data).item()

        scheduler.step()
        train_loss = running_loss / len(train_dataset)
        train_acc = running_corrects / len(train_dataset)

        test_metrics = evaluate_model(model, test_loader, criterion, device)
        elapsed = time.time() - start_time

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_metrics['loss'])
        history['test_acc'].append(test_metrics['accuracy'])
        history['test_f1'].append(test_metrics['f1'])
        history['test_auc'].append(test_metrics['auc'])

        current_total_epoch = stage1_epochs + epoch
        total_epochs = stage1_epochs + stage2_epochs

        print(f"Epoch [{current_total_epoch}/{total_epochs}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.2f}% | "
              f"Test Loss: {test_metrics['loss']:.4f} Acc: {test_metrics['accuracy']*100:.2f}% "
              f"F1: {test_metrics['f1']:.4f} AUC: {test_metrics['auc']:.4f}")

        if test_metrics['accuracy'] > best_acc:
            best_acc = test_metrics['accuracy']
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), save_path)

    print(f"\n[3/4] Fine-Tuning Complete!")
    print(f" -> Best Test Accuracy Achieved: {best_acc*100:.2f}%")
    print(f" -> Best Checkpoint Saved to: {save_path}")

    # Load best weights for final evaluation report
    model.load_state_dict(best_model_wts)
    final_metrics = evaluate_model(model, test_loader, criterion, device)

    # Print Full Classification Report
    print("\n[4/4] Final Evaluation Summary on NUAA Test Set:")
    print("=" * 60)
    print(classification_report(final_metrics['labels'], final_metrics['preds'], target_names=['Real (Client)', 'Spoof (Imposter)'], digits=4))
    print(f"Accuracy : {final_metrics['accuracy']*100:.2f}%")
    print(f"Precision: {final_metrics['precision']*100:.2f}%")
    print(f"Recall   : {final_metrics['recall']*100:.2f}%")
    print(f"F1 Score : {final_metrics['f1']*100:.2f}%")
    print(f"ROC-AUC  : {final_metrics['auc']*100:.2f}%")
    print("=" * 60)

    # Plot metrics and save
    plot_training_results(history, final_metrics['cm'], model_name, save_dir)

    return model, history, final_metrics

def plot_training_results(history, cm, model_name, save_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    # 1. Loss Curve
    axes[0].plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='#1f77b4', linewidth=2)
    axes[0].plot(epochs, history['test_loss'], 's-', label='Test Loss', color='#ff7f0e', linewidth=2)
    axes[0].set_title(f'{model_name.upper()} - Training & Test Loss')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Cross-Entropy Loss')
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # 2. Accuracy Curve
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']], 'o-', label='Train Acc (%)', color='#2ca02c', linewidth=2)
    axes[1].plot(epochs, [a * 100 for a in history['test_acc']], 's-', label='Test Acc (%)', color='#d62728', linewidth=2)
    axes[1].set_title(f'{model_name.upper()} - Accuracy Curve')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.5)

    # 3. Confusion Matrix
    im = axes[2].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    axes[2].set_title('Test Set Confusion Matrix')
    fig.colorbar(im, ax=axes[2])
    classes = ['Real', 'Spoof']
    tick_marks = np.arange(len(classes))
    axes[2].set_xticks(tick_marks)
    axes[2].set_xticklabels(classes)
    axes[2].set_yticks(tick_marks)
    axes[2].set_yticklabels(classes)

    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[2].text(j, i, format(cm[i, j], 'd'),
                         horizontalalignment="center",
                         color="white" if cm[i, j] > thresh else "black")

    axes[2].set_xlabel('Predicted Label')
    axes[2].set_ylabel('True Label')

    plt.tight_layout()
    plot_path = os.path.join(save_dir, f"{model_name}_training_metrics.png")
    plt.savefig(plot_path, dpi=300)
    print(f" -> Metrics plot saved to: {plot_path}")
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="NUAA Face Anti-Spoofing Pretrained CNN Training")
    parser.add_argument('--model', type=str, default='resnet50', choices=['resnet50', 'vgg19'], help='CNN Architecture')
    parser.add_argument('--raw_dir', type=str, default='./raw', help='Path to raw directory containing dataset text files')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--s1_epochs', type=int, default=2, help='Stage 1 Warmup Epochs')
    parser.add_argument('--s2_epochs', type=int, default=4, help='Stage 2 Fine-tuning Epochs')
    parser.add_argument('--lr_s1', type=float, default=1e-3, help='Stage 1 Learning rate')
    parser.add_argument('--lr_s2', type=float, default=1e-4, help='Stage 2 Learning rate')
    
    args = parser.parse_args()
    train_fine_tune(
        model_name=args.model,
        raw_dir=args.raw_dir,
        batch_size=args.batch_size,
        stage1_epochs=args.s1_epochs,
        stage2_epochs=args.s2_epochs,
        lr_stage1=args.lr_s1,
        lr_stage2=args.lr_s2
    )
