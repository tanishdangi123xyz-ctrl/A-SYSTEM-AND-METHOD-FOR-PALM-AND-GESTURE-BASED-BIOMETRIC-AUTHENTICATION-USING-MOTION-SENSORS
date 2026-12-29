"""
core/PalmVeinDataset.py
---------------
Unified PyTorch Dataset for 224x224 Palm Vein images.

Features:
- Loads preprocessed 224x224 images from data/processed/.
- Supports subject filtering (e.g. passing a list of 48 train subjects or 12 test subjects).
- Dynamic data augmentations for training (rotation, affine zoom, color jitter).
- Deterministic transforms for evaluation/testing (grayscale to 3-ch, normalization).
- Provides self.labels for seamless P-K sampling in the DataLoader.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


# Standard ImageNet normalization parameters for pretrained backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(is_train: bool = True, rotation_degrees: float = 30) -> T.Compose:
    """Returns data transform pipeline for training or evaluation.

    rotation_degrees: training rotation is uniform in [-r, +r]. 30 (default, chosen by the cross-validation sweep) is a small tilt;
    180 means any orientation; 0 disables rotation. Ignored when is_train is False.
    """
    if is_train:
        steps = [T.Grayscale(num_output_channels=3)]              # 1-ch -> 3-ch for ResNet backbone
        if rotation_degrees > 0:
            steps.append(T.RandomRotation(degrees=rotation_degrees, fill=0))  # Hand orientation
        steps += [
            T.RandomAffine(degrees=0, scale=(0.9, 1.0), fill=0),  # Minor distance variation
            T.ColorJitter(brightness=0.3, contrast=0.3),          # Subcutaneous illumination variation
            T.ToTensor(),                                         # [0, 255] -> [0.0, 1.0]
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
        return T.Compose(steps)
    else:
        return T.Compose([
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class PalmVeinDataset(Dataset):
    """
    Palm Vein PyTorch Dataset.

    Parameters
    ----------
    root_dir : Path or str, optional
        Path to processed dataset containing subject directories.
        Defaults to new/data/processed.
    subjects : list of str, optional
        List of subject folder names to include (e.g. ['subject001', 'subject002']).
        If None, all subjects found under root_dir are included.
    sample_filter : dict, optional
        {subject: filename or list of filenames}. For subjects listed here,
        load ONLY these files. Subjects not listed load all their images.
        If subjects is None, the subject list is taken from these keys.
    is_train : bool, default True
        If True, applies randomized data augmentations.
        If False, applies deterministic evaluation transforms.
    rotation_degrees : float, default 30
        Max training rotation (+/-). 0 turns rotation off. Training only.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        subjects: Optional[List[str]] = None,
        sample_filter: Optional[Dict[str, Union[List[str], str]]] = None,
        is_train: bool = True,
        rotation_degrees: float = 30,
    ):
        if root_dir is not None:
            self.root_dir = Path(root_dir).resolve()
        else:
            self.root_dir = Path(__file__).resolve().parent.parent / "data" / "processed"

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Processed dataset directory not found at: {self.root_dir}")

        self.is_train = is_train
        self.transform = get_transforms(is_train=is_train, rotation_degrees=rotation_degrees)

        # Discover all subjects if none specified
        all_available_subjects = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])

        if subjects is not None:
            self.subjects = sorted([s for s in subjects if s in all_available_subjects])
            missing = set(subjects) - set(self.subjects)
            if missing:
                print(f"[WARN] {len(missing)} requested subjects were not found in {self.root_dir}")
        elif sample_filter is not None:
            self.subjects = sorted([s for s in sample_filter.keys() if s in all_available_subjects])
        else:
            self.subjects = all_available_subjects

        if not self.subjects:
            raise RuntimeError(f"No valid subject directories found in {self.root_dir}")

        # Map each subject name to an integer identity class label (0, 1, 2, ...)
        self.subject_to_idx = {subj: idx for idx, subj in enumerate(self.subjects)}
        self.idx_to_subject = {idx: subj for subj, idx in self.subject_to_idx.items()}

        # Build flat list of all image samples: (file_path, label_idx, subject_name)
        self.samples: List[Tuple[Path, int, str]] = []
        for subj in self.subjects:
            subj_dir = self.root_dir / subj
            label = self.subject_to_idx[subj]

            if sample_filter is not None and subj in sample_filter:
                allowed = sample_filter[subj]
                if isinstance(allowed, str):
                    allowed = [allowed]
                # Fail loudly if a listed file is missing instead of silently skipping it
                missing_files = [f for f in allowed if not (subj_dir / f).exists()]
                if missing_files:
                    raise FileNotFoundError(f"{subj}: files in sample_filter not found: {missing_files}")
                target_imgs = [subj_dir / fname for fname in allowed]
            else:
                target_imgs = sorted(subj_dir.glob("*.png"))

            for img_file in target_imgs:
                self.samples.append((img_file, label, subj))

        # Convenience array of integer labels (required by P-K Sampler)
        self.labels: List[int] = [sample[1] for sample in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        img_path, label, subject_name = self.samples[idx]

        # Read in Grayscale
        with Image.open(img_path) as img:
            img = img.convert("L")
            tensor = self.transform(img)

        return tensor, label, subject_name
