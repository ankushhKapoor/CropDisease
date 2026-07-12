"""
transforms.py

Source images from OLID I are native 3024x3024, ~1.5MB each. torchvision's
Resize/RandomResizedCrop handle any input size fine (they downsample via
PIL internally), so no special handling is strictly required -- but
decoding + resizing a 3024x3024 JPEG on every __getitem__ call, every
epoch, is real CPU work multiplied by however many epochs you run.

If data loading becomes the bottleneck (check: GPU utilization sitting low
while CPU workers are maxed), the fix is to pre-resize the whole folder to
disk once (e.g. to 400x400) rather than resizing on the fly every epoch.
That's a one-time preprocessing script, not a change here -- ask if you
want it.

IMAGE_SIZE below is what the model actually trains on (224 is standard for
EfficientNet-B0). This is unrelated to the 3024x3024 source size; every
image gets downsized to IMAGE_SIZE regardless of its original resolution.

Train-time augmentation is intentionally heavier than plain flips/color
jitter. OLID images are all shot under fairly consistent conditions
(background, framing, lighting); real-world inference photos won't be.
TrivialAugmentWide applies one randomly chosen, randomly strengthed
transform per image from a wide pool (rotation, shear, translate,
posterize, solarize, contrast, brightness, sharpness, autocontrast,
equalize), which pushes the model to rely on more than one specific cue.
RandomPerspective adds viewpoint variation. RandomErasing forces the
model not to depend on any single patch of the leaf being visible.
"""

from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(image_size):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.TrivialAugmentWide(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_tf, eval_tf


def get_inference_transform(image_size):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])