# ============================================================
# ASL Dataset and DataLoader Utilities
# ============================================================

# Import path utilities
from pathlib import Path

# Import data handling library
import pandas as pd

# Import image handling library
from PIL import Image

# Import PyTorch dataset utilities
from torch.utils.data import Dataset, DataLoader
import torch

# Import preprocessing functions
from src.data.preprocessing import (
    get_asl_train_transforms,
    get_asl_eval_transforms
)

# ============================================================
# Custom ASL Dataset Class
# ============================================================
class ASLDataset(Dataset):
    """
    PyTorch Dataset class for ASL static image classification.
    
    This dataset:
    - reads image paths from metadata CSV files
    - loads images dynamically
    - applies preprocessing transforms
    - returns image tensors and labels
    """

    def __init__(self, dataframe, project_root, transform=None):
        """
        Initialize dataset object.
        
        Parameters:
        - dataframe: metadata dataframe
        - project_root: root project directory
        - transform: preprocessing transforms
        """
        
        # Reset dataframe indices
        self.dataframe = dataframe.reset_index(drop=True)
        
        # Store root project path
        self.project_root = Path(project_root)
        
        # Store transforms
        self.transform = transform

    def __len__(self):
        """
        Return total number of samples.
        """
        
        return len(self.dataframe)

    def __getitem__(self, index):
        """
        Return one image tensor and label.
        """
        
        # Get metadata row
        row = self.dataframe.iloc[index]

        # Construct full image path
        image_path = self.project_root / row["image_path"]

        # Load image and convert to RGB
        image = Image.open(image_path).convert("RGB")

        # Apply preprocessing transforms
        if self.transform:
            image = self.transform(image)

        # Get numeric class label
        label = int(row["class_id"])

        return image, label

# ============================================================
# Create DataLoaders
# ============================================================
def create_asl_dataloaders(
    project_root,
    train_csv,
    val_csv,
    test_csv,
    batch_size=32,
    num_workers=0,
    image_size=224
):
    """
    Create ASL train, validation, and test DataLoaders.
    
    Parameters:
    - project_root: root project directory
    - train_csv: training metadata CSV
    - val_csv: validation metadata CSV
    - test_csv: test metadata CSV
    - batch_size: batch size for DataLoaders
    - num_workers: parallel workers
    - image_size: resize dimension
    
    Returns:
    - train_loader
    - val_loader
    - test_loader
    """

    # ========================================================
    # Load Metadata CSV Files
    # ========================================================

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    test_df = pd.read_csv(test_csv)

    # ========================================================
    # Create Dataset Objects
    # ========================================================

    train_dataset = ASLDataset(
        dataframe=train_df,
        project_root=project_root,
        transform=get_asl_train_transforms(
            image_size=image_size
        )
    )

    val_dataset = ASLDataset(
        dataframe=val_df,
        project_root=project_root,
        transform=get_asl_eval_transforms(
            image_size=image_size
        )
    )

    test_dataset = ASLDataset(
        dataframe=test_df,
        project_root=project_root,
        transform=get_asl_eval_transforms(
            image_size=image_size
        )
    )

    # ========================================================
    # Create DataLoaders
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    # Return DataLoader objects
    return train_loader, val_loader, test_loader

# ============================================================
# WLASL Sequence Dataset Class
# ============================================================

class WLASLSequenceDataset(Dataset):
    """
    PyTorch Dataset class for WLASL frame sequence classification.

    This dataset:
    - reads processed frame sequence paths from metadata CSV files
    - loads 16 frames per video
    - applies image transformations to each frame
    - stacks frames into a sequence tensor
    - returns sequence tensor and class label
    """

    def __init__(
        self,
        dataframe,
        project_root,
        sequence_dir,
        transform=None,
        sequence_length=16
    ):
        """
        Initialize WLASL sequence dataset.

        Parameters:
        - dataframe: WLASL metadata dataframe
        - project_root: root project directory
        - sequence_dir: directory containing processed frame sequences
        - transform: preprocessing transform applied to each frame
        - sequence_length: number of frames per sequence
        """

        self.dataframe = dataframe.reset_index(drop=True)
        self.project_root = Path(project_root)
        self.sequence_dir = Path(sequence_dir)
        self.transform = transform
        self.sequence_length = sequence_length

    def __len__(self):
        """
        Return total number of video sequences.
        """

        return len(self.dataframe)

    def __getitem__(self, index):
        """
        Return one frame sequence tensor and class label.
        """

        row = self.dataframe.iloc[index]

        video_id = str(row["video_id"])
        label = int(row["class_id"])

        sequence_path = self.sequence_dir / video_id

        frame_tensors = []

        for frame_index in range(self.sequence_length):

            frame_path = (
                sequence_path / f"frame_{frame_index:03d}.jpg"
            )

            image = Image.open(frame_path).convert("RGB")

            if self.transform:
                image = self.transform(image)

            frame_tensors.append(image)

        sequence_tensor = torch.stack(frame_tensors)

        return sequence_tensor, label


# ============================================================
# Create WLASL Sequence DataLoaders
# ============================================================

def create_wlasl_sequence_dataloaders(
    project_root,
    train_csv,
    val_csv,
    test_csv,
    sequence_dir,
    batch_size=4,
    num_workers=0,
    image_size=224,
    sequence_length=16
):
    """
    Create WLASL train, validation, and test DataLoaders.

    Parameters:
    - project_root: root project directory
    - train_csv: training metadata CSV
    - val_csv: validation metadata CSV
    - test_csv: test metadata CSV
    - sequence_dir: processed frame sequence directory
    - batch_size: batch size for sequence batches
    - num_workers: parallel workers
    - image_size: image resize dimension
    - sequence_length: number of frames per sequence

    Returns:
    - train_loader
    - val_loader
    - test_loader
    """

    train_df = pd.read_csv(
        train_csv,
        dtype={"video_id": str}
    )
    val_df = pd.read_csv(
        val_csv,
        dtype={"video_id": str}
    )
    test_df = pd.read_csv(
        test_csv,
        dtype={"video_id": str}
    )
    
    train_dataset = WLASLSequenceDataset(
        dataframe=train_df,
        project_root=project_root,
        sequence_dir=sequence_dir,
        transform=get_asl_train_transforms(image_size=image_size),
        sequence_length=sequence_length
    )

    val_dataset = WLASLSequenceDataset(
        dataframe=val_df,
        project_root=project_root,
        sequence_dir=sequence_dir,
        transform=get_asl_eval_transforms(image_size=image_size),
        sequence_length=sequence_length
    )

    test_dataset = WLASLSequenceDataset(
        dataframe=test_df,
        project_root=project_root,
        sequence_dir=sequence_dir,
        transform=get_asl_eval_transforms(image_size=image_size),
        sequence_length=sequence_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader