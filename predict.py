"""Predict the mental state (Worry, Neutral, Reappraisal) at each second of fMRI runs.

Input: one CSV per run, one row per volume, 481 columns (the ROIs of ``external/roi_labels.csv``,
in that order). Files with the three task regressors as last columns (484 columns) are accepted:
the regressors are ignored. The values are used as they are, without standardisation.

Output: ``<out>/<name of the input>_predictions.csv``, one row per second, with the time from the
start of the run, the three outputs of the network (0 to 1, they do not sum to 1) and the state
with the highest output::

    python predict.py run1.csv run2.csv --checkpoint model.ckpt --tr 0.7 --out predictions
"""
import os
import re
from argparse import ArgumentParser

import pandas as pd
import torch

from models.lstm_v4 import LSTMClassifier

REPO = os.path.dirname(os.path.abspath(__file__))
CONDITIONS = ["worry", "neutral", "reappraisal"]
N_ROIS = 481


def _key(name):
    """Comparable form of a ROI name: 'rThal_AV_L' -> 'thalavl', 'schaefer001' -> 'schaefer1'."""
    name = re.sub(r"[^0-9a-zA-Z]", "", re.sub(r"^r(?=[A-Z])", "", str(name).strip())).lower()
    return re.sub(r"0+(\d)", r"\1", name)


def check_roi_order(columns):
    """Compare the header with ``external/roi_labels.csv``.

    Same ROIs in another order: error. Names that cannot be compared: warning.
    """
    rois = pd.read_csv(os.path.join(REPO, "external", "roi_labels.csv"))
    found = [_key(c) for c in columns]
    for expected in ([_key(n) for n in rois["name"]], [_key(n) for n in rois["label"]]):
        if found == expected:
            return
        if sorted(found) == sorted(expected):
            raise ValueError("The columns are the expected ROIs but in another order: reorder them as in "
                             "external/roi_labels.csv")
    print("Warning: the column names are not those of external/roi_labels.csv, the order of the ROIs "
          "cannot be checked")


def load_run(path, tr=1.0):
    """ROI time series of a run at one value per second, shape (seconds, 481)."""
    df = pd.read_csv(path)
    if df.shape[1] == N_ROIS + 3:
        df = df.iloc[:, :-3]
    if df.shape[1] != N_ROIS:
        raise ValueError(f"{path}: {df.shape[1]} columns, expected {N_ROIS} ROIs (or {N_ROIS + 3} with the "
                         "task regressors)")
    if df.isnull().values.any():
        raise ValueError(f"{path}: missing values")
    check_roi_order(df.columns)
    if tr != 1:  # mean of the volumes of each second, as for cohort 2 of the paper (TR = 0.7 s)
        df.index = pd.date_range("2024-01-01", periods=len(df), freq=pd.Timedelta(milliseconds=round(tr * 1000)))
        df = df.resample("1s").mean()
        if df.isnull().values.any():
            df = df.interpolate(method="cubicspline")
    return df.reset_index(drop=True)


def predict(model, run, start=10):
    """Outputs of the network from second ``start`` to the end of the run."""
    if not 0 <= start < len(run):
        raise ValueError(f"The run lasts {len(run)} s: it has nothing to predict from second {start} (--start)")
    x = torch.tensor(run.iloc[start:].values, dtype=torch.float32).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        y = model(x)[0].numpy()
    out = pd.DataFrame(y, columns=CONDITIONS)
    out.insert(0, "time_s", range(start, start + len(out)))
    out["state"] = out[CONDITIONS].idxmax(axis=1)
    return out


def main():
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+", help="CSV files of the ROI time series")
    parser.add_argument("--checkpoint", required=True, help="Trained model (.ckpt)")
    parser.add_argument("--tr", type=float, default=1.0, help="Repetition time of the runs in seconds")
    parser.add_argument("--start", type=int, default=10,
                        help="First second given to the network (default 10, start of the task in the paper)")
    parser.add_argument("--out", default="predictions", help="Output folder")
    args = parser.parse_args()

    names = [os.path.splitext(os.path.basename(p))[0] for p in args.runs]
    if len(set(names)) < len(names):  # e.g. one file of the same name per participant
        names = [re.sub(r"[^0-9a-zA-Z]+", "_", os.path.splitext(p)[0]).strip("_") for p in args.runs]
    model = LSTMClassifier.load_from_checkpoint(args.checkpoint, map_location="cpu")
    os.makedirs(args.out, exist_ok=True)
    for path, name in zip(args.runs, names):
        output = os.path.join(args.out, f"{name}_predictions.csv")
        predict(model, load_run(path, args.tr), args.start).to_csv(output, index=False)
        print(output)


if __name__ == "__main__":
    main()
