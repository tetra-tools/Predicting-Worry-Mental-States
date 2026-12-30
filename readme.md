# Predicting Worry Mental States using Long Short-Term Memory (LSTM) Recurrent Deep Neural Networks

A bidirectional LSTM network reads regional fMRI time series (481 regions) and gives, at each
second, the mental state of the participant during a worry induction and reappraisal task:
**Worry**, **Neutral** or **Reappraisal**.

This repository contains what is needed to **use the model**: the network, the preparation of
its input, the prediction script and the training script. It accompanies:

> Campion J.Y., Desmidt T., Gross J.J., Tudorascu D.L., Andreescu C., Karim H.T.
> **Predicting Worry Mental States using Long Short-Term Memory (LSTM) Recurrent Deep Neural Networks.**
> *medRxiv* (2026). doi: [10.64898/2026.08.14.26360462](https://doi.org/10.64898/2026.08.14.26360462)

The analyses of the paper (SHAP attributions, statistics, figures) and the pre-specified
[protocol](https://github.com/tetra-tools/Predicting-Worry-Mental-States/blob/fec80a4/PROTOCOL.md)
are no longer on `main`. They remain available at commit
[`fec80a4`](https://github.com/tetra-tools/Predicting-Worry-Mental-States/tree/fec80a4).

## Installation

```bash
git clone https://github.com/tetra-tools/Predicting-Worry-Mental-States.git
cd Predicting-Worry-Mental-States
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Predict

```bash
python predict.py run1.csv run2.csv --checkpoint model.ckpt --out predictions
```

**Trained weights.** They are not distributed in this repository: use a checkpoint obtained from
the authors, or train the model on your own data ([below](#train)).

**Input.** One CSV per run, one row per volume, with the mean time series of the 481 regions of
[`external/roi_labels.csv`](external/roi_labels.csv), in that order (400 cortical parcels of
Schaefer-2018, then 81 regions of AAL3). The script stops if the regions are in another order, or
if values are missing. It does not standardise the values: prepare the runs as those used to
train the checkpoint.

**Repetition time.** The model works at one value per second. For another repetition time, add
for example `--tr 0.7`: the volumes of each second are averaged, as for the second cohort of the paper.

**Output.** `predictions/<run>_predictions.csv`, one row per second:

| Column | Content |
|---|---|
| `time_s` | second from the start of the run (the first 10 s are skipped, see `--start`) |
| `worry`, `neutral`, `reappraisal` | outputs of the network, from 0 to 1. They are not probabilities and do not sum to 1 |
| `state` | condition with the highest output |

From Python:

```python
from models.lstm_v4 import LSTMClassifier
from predict import load_run, predict

model = LSTMClassifier.load_from_checkpoint("model.ckpt", map_location="cpu")
states = predict(model, load_run("run1.csv", tr=0.7))
```

## Train

```bash
export WORRY_DATA_ROOT=/path/to/Studies
python train.py
```

Expected files, one per participant (`9xxxxx`) and session (`8xxxxx`), at one volume per second:

```
$WORRY_DATA_ROOT/FINA/Public/Analysis/data/<9xxxxx>/<8xxxxx>/step02_WorryInduction/schaeffer_subcortical_timeseries.csv
```

Each has 484 columns: the 481 regions, then the task regressors Worry, Neutral and Reappraisal
(from -0.2 to 1.2). The identifiers are read from the paths, so `WORRY_DATA_ROOT` itself must not
contain runs of digits such as `9xxxxx`.

Participants are split into 80 % for training and 20 % for validation. The best checkpoint
(lowest validation loss) is written to `checkpoints/lstm_v4_version<n>/`. The random windows are
kept in `cached_data/` and reused by later runs.

The defaults are the settings stored in the published checkpoint:

| Setting | Value |
|---|---|
| Windows | 100 random windows of 20 s per participant, batches of 32 |
| Loss | mean absolute error with the task regressors rescaled to [0, 1], at every second |
| Optimiser | AdamW, learning rate 5e-4, weight decay 0.2, gradient clipping 0.8 |
| Schedule | cosine annealing with warm restarts every 5 epochs, minimum 1e-4 |
| Regularisation | dropout 0.1; each window is mixed with another one of the batch, `x ← (x + λ·x_perm) / (1 + λ)`, with λ from 0.5 to 0 over 200 epochs |
| Starting weights (read in the code, not stored in the checkpoint) | LSTM: Xavier uniform (input) and orthogonal (recurrent), gain 0.8; every other layer: PyTorch default |
| Length | 250 epochs, no early stopping |

Until commit `fec80a4`, this page and the training script gave other values (`plateau`
scheduler, λ from 0.3 to 0.2, early stopping), which are not those of the published model.

## Model

| Stage | Layers |
|---|---|
| Input | 481 regions → Linear 512, ReLU, Dropout, LayerNorm → Linear 256, ReLU |
| Recurrent | 2 residual blocks: bidirectional LSTM → Linear, ReLU, Dropout, LayerNorm (256 → 256 → 128) |
| Output | Linear 64, ReLU, Dropout, LayerNorm → Linear 3 → (tanh + 1) / 2 |

```
├── predict.py               states of new runs
├── train.py                 training
├── models/lstm_v4.py        network (PyTorch Lightning)
├── datasets/                training windows and split by participant
├── external/roi_labels.csv  the 481 input regions, in order
└── config.py                folders used by train.py
```

## Limits

- The network is bidirectional: each prediction also uses the seconds that follow. It runs on a
  recorded time series, not in real time.
- It was trained on one task (blocks of 35 s) in older adults. Nothing here supports its use on
  other tasks or populations, or for clinical decisions.
- The fMRI and clinical data are not public; they are available from the corresponding authors
  upon reasonable request. The repository contains no participant data.

## Citation

```bibtex
@article{campion2026worry,
  title   = {Predicting Worry Mental States using Long Short-Term Memory (LSTM) Recurrent Deep Neural Networks},
  author  = {Campion, Jacques-Yves and Desmidt, Thomas and Gross, James J. and Tudorascu, Dana L. and Andreescu, Carmen and Karim, Helmet T.},
  journal = {medRxiv},
  year    = {2026},
  doi     = {10.64898/2026.08.14.26360462}
}
```

See also [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The atlases remain under the terms of
their original sources. The data of the two cohorts and the trained model are not part of this
repository and are not covered by this license.
