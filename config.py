"""
config.py -- every setting for the project lives here.

A dataclass is just a class that is mostly a bag of named values. Defaults are
tuned for a small CPU-only machine: the model has roughly 650k parameters and
trains in a few minutes or less.

Change a value here (or build your own Config in code) and every other file
picks it up automatically.
"""

import os
from dataclasses import dataclass

import torch

# Folder that contains this file. Paths below are built from it, so you can run
# the scripts from any working directory.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass
class Config:
    # ---------------------------------------------------------------- model
    block_size: int = 128      # context window: how many characters the model sees at once
    n_layer: int = 20           # number of Transformer blocks stacked on top of each other
    n_head: int = 16            # attention heads per block (n_embd must divide evenly by this)
    n_embd: int = 2048          # size of the vector that represents each character
    dropout: float = 0.1       # randomly zero 10% of activations while training (fights overfitting)
    vocab_size: int = 0        # number of distinct characters; filled in from the tokenizer

    # ------------------------------------------------------------- training
    batch_size: int = 16       # how many text windows we train on per step
    learning_rate: float = 3e-4
    max_iters: int = 1000      # training steps when training from scratch

    # ---------------------------------------------------------- fine-tuning
    fine_tune_iters: int = 200     # training steps for --resume / --finetune / chat's /retrain
    fine_tune_lr: float = 1e-4     # smaller learning rate so we nudge the model instead of shaking it
    taught_oversample: int = 3     # during fine-tuning, repeat data/taught.txt this many extra
                                   # times so freshly taught examples are learned quickly

    # --------------------------------------------------------------- device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------------------------------------------------------- paths
    corpus_path: str = os.path.join(BASE_DIR, "data", "corpus.txt")
    taught_path: str = os.path.join(BASE_DIR, "data", "taught.txt")
    checkpoint_dir: str = os.path.join(BASE_DIR, "checkpoints")

    @property
    def model_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "model.pt")

    @property
    def tokenizer_path(self) -> str:
        return os.path.join(self.checkpoint_dir, "tokenizer.json")

    def model_args(self) -> dict:
        """The settings that decide the *shape* of the model.

        These are saved inside model.pt so chat.py can rebuild exactly the same
        network later, even if you edit the defaults above in the meantime.
        """
        keys = ("block_size", "n_layer", "n_head", "n_embd", "dropout", "vocab_size")
        return {k: getattr(self, k) for k in keys}
