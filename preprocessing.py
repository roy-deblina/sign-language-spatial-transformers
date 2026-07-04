# ============================================================
# ASL Image Preprocessing Utilities
# ============================================================

# Import torchvision transforms
from torchvision import transforms

# ============================================================
# Global Image Configuration
# ============================================================

# Standard image size for:
# - CNNs
# - Vision Transformers (ViTs)
# - Convolutional Vision Transformers (CvTs)
IMAGE_SIZE = 224

# ImageNet normalization statistics
# Used because pretrained models are trained on ImageNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================
# Training Transformations
# ============================================================
def get_asl_train_transforms(image_size=IMAGE_SIZE):
    """
    Return preprocessing transforms for ASL training images.
    
    Steps:
    - Resize image
    - Convert image to tensor
    - Normalize using ImageNet statistics
    """
    
    return transforms.Compose([
        
        # Resize image to standard dimensions
        transforms.Resize((image_size, image_size)),
        
        # Convert PIL image to PyTorch tensor
        transforms.ToTensor(),
        
        # Normalize tensor using ImageNet statistics
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])

# ============================================================
# Validation and Test Transformations
# ============================================================
def get_asl_eval_transforms(image_size=IMAGE_SIZE):
    """
    Return preprocessing transforms for validation/test images.
    
    Steps:
    - Resize image
    - Convert image to tensor
    - Normalize using ImageNet statistics
    """
    
    return transforms.Compose([
        
        # Resize image to standard dimensions
        transforms.Resize((image_size, image_size)),
        
        # Convert PIL image to PyTorch tensor
        transforms.ToTensor(),
        
        # Normalize tensor using ImageNet statistics
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        )
    ])