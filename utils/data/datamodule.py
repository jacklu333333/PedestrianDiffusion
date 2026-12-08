import os
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import ConcatDataset, DataLoader

from ..transform import Time2Frequency, rotationNoise
from .official import build_ridi, build_ronin


def _env_int(name):
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    return int(value)


class odomDataModule(pl.LightningDataModule):
    def __init__(self, config, data_dir="./datasets"):
        super().__init__()
        self.config = config
        self.data_dir = Path(data_dir)
        base = (
            self.data_dir.parent
            if self.data_dir.name in ("RoNIN", "RoNINs", "RIDI")
            else self.data_dir
        )
        self.base = base
        self.ronin_root = base / "RoNIN"
        self.ridi_root = base / "RIDI"
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.pred_dataset = None

    def _build_transform(self, mode):
        transform = torch.nn.Sequential()
        if mode == "train" and self.config["pre_augmentation"]["enabled"]:
            pre = {
                "probability": self.config["pre_augmentation"]["probability"],
                "mode": self.config["pre_augmentation"]["mode"],
                "label_transform": True,
                "degree": self.config["pre_augmentation"]["degree"],
            }
            transform.add_module("pre_rotationNoise", rotationNoise(pre))
            transform.add_module(
                "rotationNoise",
                rotationNoise(self.config["augmentation"]["rotationNoise"]),
            )
        transform.add_module(
            "Time2Frequency",
            Time2Frequency(n_fft=self.config["n_fft"]),
        )
        return transform

    def _common(self, mode):
        return {
            "window_size": self.config["window_size"],
            "stride": self.config["stride"],
            "sampling_rate": self.config["sampling_rate"],
            "transform": self._build_transform(mode),
            "encoding": self.config["encoding"],
            "max_sequences": _env_int("PD_MINIMAL_MAX_SEQ"),
            "max_windows": _env_int("PD_MINIMAL_MAX_WIN"),
        }

    def gen_dataset(self, mode, dataset=None):
        dataset = dataset or self.config["dataset"]
        common = self._common(mode)
        if dataset in ("RoNIN", "RoNINs"):
            main = build_ronin(self.ronin_root, mode, **common)
            if dataset == "RoNINs" and mode == "test":
                unseen = build_ronin(self.ronin_root, "test_unseen", **common)
                return ConcatDataset([main, unseen])
            return main
        if dataset == "RoNIN_unseen":
            return build_ronin(self.ronin_root, "test_unseen", **common)
        if dataset == "RIDI":
            return build_ridi(self.ridi_root, mode, **common)
        if dataset == "hybrid":
            ronin = build_ronin(self.ronin_root, mode, **common)
            ridi = build_ridi(self.ridi_root, mode, **common)
            return ConcatDataset([ronin, ridi])
        raise ValueError(f"Unsupported dataset: {dataset}")

    def setup(self, stage="fit"):
        if stage == "fit":
            if self.train_dataset is None:
                self.train_dataset = self.gen_dataset("train")
            if self.val_dataset is None:
                self.val_dataset = self.gen_dataset("val")
        elif stage == "test":
            if self.test_dataset is None:
                self.test_dataset = self.gen_dataset("test")
        elif stage == "predict":
            if self.pred_dataset is None:
                self.pred_dataset = self.gen_dataset("test")

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            pin_memory=self.config["pin_memory"],
            drop_last=False,
            num_workers=self.config["num_workers"],
            persistent_workers=self.config["num_workers"] > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config["batch_size"] * 4,
            shuffle=False,
            pin_memory=self.config["pin_memory"],
            drop_last=False,
            num_workers=self.config["num_workers"],
            persistent_workers=self.config["num_workers"] > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config["batch_size"] * 4,
            shuffle=False,
            pin_memory=self.config["pin_memory"],
            drop_last=False,
            num_workers=self.config["num_workers"],
            persistent_workers=self.config["num_workers"] > 0,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.pred_dataset,
            batch_size=self.config["batch_size"],
            shuffle=False,
            pin_memory=self.config["pin_memory"],
            drop_last=False,
            num_workers=self.config["num_workers"],
            persistent_workers=self.config["num_workers"] > 0,
        )
