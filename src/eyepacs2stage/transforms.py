from __future__ import annotations
from torchvision import transforms

IMAGENET_MEAN=(0.485,0.456,0.406)
IMAGENET_STD=(0.229,0.224,0.225)


def build_transforms(image_size: int = 384):
    # exactPNG384 inputs are already spatially normalized. Keep augmentation conservative.
    train=transforms.Compose([
        transforms.Resize((image_size,image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.10,contrast=0.10,saturation=0.05,hue=0.0),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN,IMAGENET_STD),
    ])
    val=transforms.Compose([
        transforms.Resize((image_size,image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN,IMAGENET_STD),
    ])
    return train,val
