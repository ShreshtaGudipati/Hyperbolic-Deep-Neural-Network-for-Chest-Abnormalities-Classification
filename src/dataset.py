import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from medmnist import ChestMNIST
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np


class ChestDataModule(pl.LightningDataModule):
    def __init__(self, batch_size=32, num_workers=2):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers

        # Train transforms
        self.train_transform = A.Compose([
            A.Resize(224, 224),
            A.HorizontalFlip(p=0.5),
            A.CLAHE(clip_limit=2.0, p=1.0),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

        # Validation transforms (NO augmentation)
        self.val_transform = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def setup(self, stage=None):
        self.train_set = ChestMNIST(split='train', download=True)
        self.val_set = ChestMNIST(split='val', download=True)

        # Compute class imbalance weights
        labels = self.train_set.labels
        num_pos = np.sum(labels, axis=0)
        num_neg = len(labels) - num_pos

        self.pos_weights = torch.tensor(
            num_neg / (num_pos + 1e-5),
            dtype=torch.float
        )

    def _train_collate(self, batch):
        images, labels = zip(*batch)

        images = [
            self.train_transform(image=np.array(img.convert("RGB")))["image"]
            for img in images
        ]

        return torch.stack(images), torch.tensor(np.array(labels))

    def _val_collate(self, batch):
        images, labels = zip(*batch)

        images = [
            self.val_transform(image=np.array(img.convert("RGB")))["image"]
            for img in images
        ]

        return torch.stack(images), torch.tensor(np.array(labels))

    def train_dataloader(self):
        return DataLoader(
            self.train_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self._train_collate
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=self._val_collate
        )