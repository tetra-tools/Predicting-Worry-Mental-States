"""Training and validation windows, split by participant (80 % / 20 %)."""
import math

import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Subset

from config import DATA_ROOT
from datasets.TimeSeriesDataset import TimeSeriesDataset


class TimeSeriesDataModule(pl.LightningDataModule):
    def __init__(self, base_dir=DATA_ROOT, window_timeserie=20, samples_per_file=100, batch_size=32,
                 num_workers=20, ratio_train_val=.8, seed=123):
        super().__init__()
        self.base_dir = base_dir
        self.window_timeserie = window_timeserie
        self.samples_per_file = samples_per_file
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.ratio_train_val = ratio_train_val
        self.seed = seed
        self.train_dataset = self.val_dataset = None

    def setup(self, stage=""):
        if self.train_dataset is not None:
            return
        dataset = TimeSeriesDataset(self.base_dir, self.window_timeserie, self.samples_per_file, self.seed)
        participant = np.array([dataset.identifiers(i)[0] for i in range(len(dataset))])
        participants = np.unique(participant)
        n = len(participants)
        n_val = n - math.floor(n * self.ratio_train_val)
        held_out = participants[np.random.default_rng(seed=self.seed).choice(n, n_val, replace=False)]
        in_val = np.isin(participant, held_out)
        self.train_dataset = Subset(dataset, np.flatnonzero(~in_val).tolist())
        self.val_dataset = Subset(dataset, np.flatnonzero(in_val).tolist())
        print(f"{n} participants: {n - n_val} for training, {n_val} for validation")

    def _loader(self, dataset, shuffle):
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=shuffle, num_workers=self.num_workers,
                          persistent_workers=self.num_workers > 0)

    def train_dataloader(self):
        return self._loader(self.train_dataset, True)

    def val_dataloader(self):
        return self._loader(self.val_dataset, False)
