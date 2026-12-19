"""
train.py -- train the model from scratch, or fine-tune an existing checkpoint.

    python train.py                 # from scratch, config.max_iters steps
    python train.py --resume        # continue from checkpoints/model.pt (fine-tune settings)
    python train.py --finetune      # same as --resume
    python train.py --iters 5       # override the number of steps (handy for a quick test)

The training idea, in one paragraph: take the whole corpus as one long string of
character ids. Repeatedly cut out random windows of block_size characters. For
every position in a window, the "answer" is simply the next character. Measure
how wrong the model's guesses are (the loss), compute how to nudge every weight
to be a little less wrong (backward), and apply the nudge (optimizer step).
"""

import argparse
import os
import time
from dataclasses import replace

import torch

from config import Config
from model import GPT, load_checkpoint, save_checkpoint
from tokenizer import CharTokenizer


def read_text(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_training_text(cfg, finetune):
    """The corpus, plus extra copies of data/taught.txt when fine-tuning.

    Everything in taught.txt is already inside corpus.txt too. Repeating it only
    makes freshly taught examples count for more during a short fine-tune.
    """
    text = read_text(cfg.corpus_path)
    if finetune and cfg.taught_oversample > 0 and os.path.exists(cfg.taught_path):
        taught = read_text(cfg.taught_path).strip("\n")
        if taught:
            text = text.rstrip("\n") + "\n\n" + (taught + "\n\n") * cfg.taught_oversample
    return text


def get_batch(data, block_size, batch_size, device):
    """Random windows. x is the input, y is the same window shifted one step ahead."""
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def train_model(cfg, resume=False, iters=None, lr=None, log_every=50):
    """Train (or fine-tune) and save checkpoints/model.pt. Returns the trained model."""
    text = build_training_text(cfg, finetune=resume)

    if resume:
        # Fine-tune: reuse the saved tokenizer and weights, with the gentler settings.
        if not (os.path.exists(cfg.model_path) and os.path.exists(cfg.tokenizer_path)):
            raise FileNotFoundError(
                "No checkpoint to resume from. Train from scratch first:  python train.py"
            )
        tok = CharTokenizer.load(cfg.tokenizer_path)
        model, args = load_checkpoint(cfg.model_path, cfg.device)
        cfg = replace(cfg, **args)             # use the shape the checkpoint was built with
        iters = iters or cfg.fine_tune_iters
        lr = lr or cfg.fine_tune_lr
    else:
        # From scratch: build a fresh vocabulary from the corpus and a fresh model.
        tok = CharTokenizer()
        tok.fit(text)
        tok.save(cfg.tokenizer_path)
        cfg = replace(cfg, vocab_size=tok.vocab_size)
        model = GPT(cfg)
        iters = iters or cfg.max_iters
        lr = lr or cfg.learning_rate

    if tok.vocab_size != cfg.vocab_size:
        raise ValueError("Tokenizer and checkpoint disagree on vocab size. Retrain from scratch.")

    odd = tok.unknown_chars(text)
    if odd:
        print(f"Warning: characters not in the vocabulary will be treated as <unk>: {''.join(odd)!r}")

    data = torch.tensor(tok.encode(text), dtype=torch.long)
    if len(data) < cfg.block_size + 2:
        raise ValueError(
            f"Corpus is too short ({len(data)} characters) for block_size={cfg.block_size}."
        )

    model.to(cfg.device)
    model.train()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{'Fine-tuning' if resume else 'Training'} on {cfg.device}: "
          f"{n_params / 1e6:.2f}M parameters, {len(data):,} characters, "
          f"vocab {tok.vocab_size}, {iters} steps, lr {lr}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    step = 0
    running_loss, running_n = 0.0, 0
    start = time.time()
    try:
        for step in range(1, iters + 1):
            x, y = get_batch(data, cfg.block_size, cfg.batch_size, cfg.device)
            _, loss = model(x, y)                                    # forward pass
            optimizer.zero_grad(set_to_none=True)
            loss.backward()                                          # compute gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # avoid huge updates
            optimizer.step()                                         # nudge the weights

            running_loss += loss.item()
            running_n += 1
            if step % log_every == 0 or step == iters:
                print(f"step {step:5d}/{iters} | train loss {running_loss / running_n:.4f} "
                      f"| {time.time() - start:6.1f}s")
                running_loss, running_n = 0.0, 0
    except KeyboardInterrupt:
        print(f"\nInterrupted at step {step}; saving what we have so far.")

    save_checkpoint(model, cfg.model_path)
    print(f"Saved {cfg.model_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train or fine-tune the tiny chatbot model.")
    parser.add_argument("--resume", action="store_true",
                        help="continue from checkpoints/model.pt using the fine-tune settings")
    parser.add_argument("--finetune", action="store_true", help="alias for --resume")
    parser.add_argument("--iters", type=int, default=None, help="override number of training steps")
    parser.add_argument("--lr", type=float, default=None, help="override the learning rate")
    parser.add_argument("--log-every", type=int, default=50, help="print the loss every N steps")
    parser.add_argument("--ckpt-dir", default=None, help="where to read/write model.pt and tokenizer.json")
    args = parser.parse_args()

    cfg = Config()
    if args.ckpt_dir:
        cfg = replace(cfg, checkpoint_dir=args.ckpt_dir)

    torch.manual_seed(1337)   # same seed -> same results from run to run
    train_model(cfg, resume=args.resume or args.finetune,
                iters=args.iters, lr=args.lr, log_every=args.log_every)


if __name__ == "__main__":
    main()
