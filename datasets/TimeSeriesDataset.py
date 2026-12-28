"""Training windows: regional time series and task regressors of the worry induction task.

Each ``schaeffer_subcortical_timeseries.csv`` has one row per second and 484 columns: the 481
ROI time series, in the order of ``external/roi_labels.csv``, then the three task regressors
(Worry, Neutral, Reappraisal), which range from -0.2 to 1.2 and are rescaled to [0, 1].

The windows are drawn with NumPy's global generator (seeded by ``train.set_seed``) and cached
in ``config.CACHE_DIR``. Delete the cache to draw them again.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from config import CACHE_DIR, DATA_ROOT

TASK_START = 10  # seconds before the first task block, never used
PATTERN = "FINA/Public/Analysis/data/9*"
FILE = "step02_WorryInduction/schaeffer_subcortical_timeseries.csv"


class TimeSeriesDataset(Dataset):
    """Random windows of each participant.

    Args:
        base_dir: Folder of the time series (see ``config.py``)
        window_timeserie: Window length in seconds
        samples_per_file: Random windows per participant
        seed: Only used in the name of the cache (NumPy is seeded beforehand)
        cache_dir: Folder of the window caches
    """

    def __init__(self, base_dir=DATA_ROOT, window_timeserie=20, samples_per_file=100, seed=123,
                 cache_dir=CACHE_DIR):
        self.window_timeserie = window_timeserie
        self.samples_per_file = samples_per_file
        cache_file = os.path.join(
            cache_dir, f"cache_data-TASK_FINA_size-{window_timeserie}_sample-{samples_per_file}"
                       f"_roi-wSubcortical_seed-{seed}.pt")
        if os.path.exists(cache_file):
            print(f"Loading cached data from {cache_file}")
            self.samples = torch.load(cache_file, weights_only=False, map_location="cpu")["samples"]
        else:
            self.samples = self._draw_windows(self._find_files(base_dir))
            os.makedirs(cache_dir, exist_ok=True)
            torch.save({"samples": self.samples}, cache_file)

    @staticmethod
    def _find_files(base_dir):
        """Time-series file of the first session of each participant, sorted by identifier."""
        files = []
        for subject_dir in sorted(glob.glob(os.path.join(base_dir, PATTERN))):
            sessions = sorted(glob.glob(os.path.join(subject_dir, "8*")))
            if sessions and os.path.exists(os.path.join(sessions[0], FILE)):
                files.append(os.path.join(sessions[0], FILE))
        if not files:
            raise FileNotFoundError(f"No {FILE} under {os.path.join(base_dir, PATTERN)}/8*")
        return files

    def _draw_windows(self, files):
        samples = []
        for path in tqdm(files, desc="Drawing the windows"):
            df = pd.read_csv(path)
            if df.isnull().values.any():
                print(f"Skipped, missing values: {path}")
                continue
            last_start = len(df) - self.window_timeserie
            if last_start <= TASK_START:
                print(f"Skipped, {len(df)} s, too short for windows of {self.window_timeserie} s after second "
                      f"{TASK_START}: {path}")
                continue
            for _ in range(self.samples_per_file):
                start = np.random.randint(TASK_START, last_start)
                window = torch.tensor(df.iloc[start:start + self.window_timeserie].values, dtype=torch.float32)
                samples.append({
                    "features": window[:, :-3].contiguous(),
                    "labels": (window[:, -3:] + 0.2) / 1.4,
                    "file_path": path,
                    "start_idx": start,
                })
        if not samples:
            raise ValueError("No window could be drawn: see the messages above")
        return samples

    def identifiers(self, idx):
        """(participant, session) of a window, read from its path (9xxxxx/8xxxxx)."""
        return re.search(r"^.+(9[0-9]{5}).+(8[0-9]{5}).+$", self.samples[idx]["file_path"]).groups()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]["features"], self.samples[idx]["labels"]
