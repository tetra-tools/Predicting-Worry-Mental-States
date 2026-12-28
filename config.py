"""Data paths, set with environment variables (relative paths are taken from the repository root).

WORRY_DATA_ROOT   folder of the training time series (default: ``data/``), laid out as
                  <WORRY_DATA_ROOT>/FINA/Public/Analysis/data/<9xxxxx>/<8xxxxx>/step02_WorryInduction/
                  schaeffer_subcortical_timeseries.csv
WORRY_CACHE_DIR   folder of the window caches (default: ``cached_data/``)

Only ``train.py`` uses them; ``predict.py`` takes its files on the command line.
"""
import os

REPO = os.path.dirname(os.path.abspath(__file__))


def _path(variable, default):
    return os.path.join(REPO, os.path.expanduser(os.environ.get(variable, default)))


DATA_ROOT = _path("WORRY_DATA_ROOT", "data")
CACHE_DIR = _path("WORRY_CACHE_DIR", "cached_data")
