import torch
import torch.nn as nn
import torchvision.models as models

def build_model(model_name='resnet50', num_classes=2, pretrained=True, freeze_backbone=False):
    """
    Builds a pretrained CNN model (ResNet50 or VGG19) fine-tuned for Face Anti-Spoofing.
    
    Args:
        model_name (str): 'resnet50' or 'vgg19' / 'vgg19_bn'
        num_classes (int): Number of output classes (2 for Real vs Spoof)
        pretrained (bool): Whether to use ImageNet pretrained weights
        freeze_backbone (bool): Whether to freeze backbone feature extractor layers initially
    """
    model_name = model_name.lower()
    
    if 'resnet50' in model_name:
        try:
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            model = models.resnet50(weights=weights)
        except AttributeError:
            model = models.resnet50(pretrained=pretrained)
            
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
                
        # Replace classification head
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )
        
    elif 'vgg19' in model_name:
        try:
            weights = models.VGG19_BN_Weights.DEFAULT if pretrained else None
            model = models.vgg19_bn(weights=weights)
        except AttributeError:
            model = models.vgg19_bn(pretrained=pretrained)
            
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
                
        # Replace classifier
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 256),
            nn.ReLU(True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}. Supported models: 'resnet50', 'vgg19'.")

    return model

def unfreeze_layers(model, unfreeze_from_layer=None):
    """
    Unfreezes parameters for fine-tuning.
    If unfreeze_from_layer is None, unfreezes all parameters.
    """
    for param in model.parameters():
        param.requires_grad = True
