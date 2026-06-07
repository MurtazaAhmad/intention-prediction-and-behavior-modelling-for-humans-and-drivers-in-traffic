"""Experiment logging utilities."""
import logging
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger

def get_writer(log_dir: str) -> SummaryWriter:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir)
