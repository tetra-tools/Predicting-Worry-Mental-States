"""Train the LSTM classifier of worry-related mental states.

The participants are split into a training set (80 %) and a validation set (20 %); the
checkpoint with the lowest validation L1 loss is kept. The defaults are the settings stored in
the published checkpoint::

    python train.py
"""
import os
import random
from argparse import ArgumentParser

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from config import DATA_ROOT
from datasets.TimeSeriesDataModule import TimeSeriesDataModule
from models.lstm_v4 import LSTMClassifier


def set_seed(seed):
    """Seed Python, NumPy (which draws the training windows) and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(args):
    set_seed(args.seed)
    if not args.use_gpu:
        torch.set_num_threads(args.num_workers or 1)

    datamodule = TimeSeriesDataModule(
        base_dir=DATA_ROOT, window_timeserie=args.window_size, samples_per_file=args.samples_per_subject,
        batch_size=args.batch_size, num_workers=args.num_workers, seed=args.seed)
    datamodule.setup()

    model = LSTMClassifier(
        input_channels=481,  # 400 Schaefer cortical + 81 AAL3 subcortical ROIs
        hidden_size=256,
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate,
        weight_decay=args.weight_decay,
        gradient_clip_val=args.gradient_clip_val,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        noise_duration=args.noise_duration,
        scheduler=args.scheduler,
        cosine_annealing_T0=args.cosine_annealing_T0,
        logger_type='csv',
    )

    logger = CSVLogger("logs", name="lstm_v4")
    folder = os.path.join("checkpoints", f"lstm_v4_version{logger.version}")
    trainer = pl.Trainer(
        max_epochs=args.max_epochs,
        accelerator='gpu' if args.use_gpu else 'cpu',
        devices=1,
        logger=logger,
        callbacks=[
            ModelCheckpoint(dirpath=folder, filename="model_best_score={val_loss:.4f}", monitor='val_loss',
                            mode='min', save_top_k=1),
            LearningRateMonitor(logging_interval='epoch'),
        ],
        deterministic=True,
        gradient_clip_val=args.gradient_clip_val,
    )
    trainer.fit(model, datamodule)
    print(f"Best checkpoint: {trainer.checkpoint_callback.best_model_path}")


def build_parser():
    parser = ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument('--learning_rate', type=float, default=5e-4)
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=0.2)
    parser.add_argument('--gradient_clip_val', type=float, default=0.8)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--max_epochs', type=int, default=250)
    parser.add_argument('--scheduler', default='cosine', choices=['cosine', 'plateau'])
    parser.add_argument('--cosine_annealing_T0', type=int, default=5, help='Epochs between two warm restarts')
    parser.add_argument('--noise_max', type=float, default=0.5, help='Initial input-mixing level')
    parser.add_argument('--noise_min', type=float, default=0.0, help='Final input-mixing level')
    parser.add_argument('--noise_duration', type=int, default=200, help='Epochs from noise_max to noise_min')
    parser.add_argument('--window_size', type=int, default=20, help='Window length in seconds')
    parser.add_argument('--samples_per_subject', type=int, default=100, help='Random windows per participant')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--num_workers', type=int, default=20, help='Data workers (and CPU threads without GPU)')
    parser.add_argument('--use_gpu', action='store_true', help='Train on GPU (the published model was trained on CPU)')
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
