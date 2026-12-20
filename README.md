# tiny-slm

A small GPT-style chatbot written from scratch in Python and PyTorch, meant to be
read, understood, and trained on a CPU. There are no pretrained weights, no
Hugging Face, and no external tokenizer. The tokenizer works on single characters.

```
tiny-slm/
├── config.py        all settings (a dataclass with small CPU-friendly defaults)
├── tokenizer.py     character-level tokenizer with <unk>, saved as JSON
├── model.py         the Transformer: attention, MLP, blocks, generate()
├── train.py         train from scratch, or fine-tune an existing checkpoint
├── chat.py          terminal chatbot with /teach, /learn and /retrain
├── wiki.py          Wikipedia lookup used by /learn (standard library only)
├── data/
│   ├── corpus.txt   seed conversations (grows when you /teach)
│   └── taught.txt   created by /teach and /learn; only the examples you added
├── checkpoints/     model.pt and tokenizer.json appear here after training
└── requirements.txt
```

## 1. Setup (Arch Linux, CPU only)

```bash
sudo pacman -S --needed python python-pip

cd tiny-slm
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# CPU-only PyTorch (a much smaller download than the default CUDA build)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Check that it works:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If `pip` cannot find a PyTorch wheel for your Python version (Arch ships very
recent Pythons), either create the venv with an older interpreter, or use the
system package and let the venv see it:

```bash
sudo pacman -S python-pytorch
python -m venv --system-site-packages .venv
```

Every later session, activate the environment again with `source .venv/bin/activate`.

## 2. Train from scratch

```bash
python train.py
```

It reads `data/corpus.txt`, builds `checkpoints/tokenizer.json`, trains for
`max_iters` (1000) steps, prints the average loss every 50 steps with elapsed
time, and saves `checkpoints/model.pt`. On a low-end CPU this should take
minutes rather than hours; the log shows how long it actually takes.

Handy options:

| Command | What it does |
|---|---|
| `python train.py --iters 5` | quick sanity run (add `--ckpt-dir /tmp/slm-test` to keep your real checkpoint safe) |
| `python train.py --resume` | continue from `checkpoints/model.pt` for `fine_tune_iters` (200) steps at `fine_tune_lr` (1e-4) |
| `python train.py --finetune` | same as `--resume` |
| `python train.py --resume --iters 1000 --lr 3e-4` | keep training for longer at a normal learning rate |
| `python train.py --log-every 10` | print the loss more often |

Training from scratch always rebuilds the tokenizer from the corpus. Resuming
reuses the saved tokenizer, because the model's weights are tied to it.

The loss should start near 4.5 (random guessing among ~97 characters) and fall steadily; that means it is learning. With a
corpus this small the model mostly memorises it: it answers the seeded questions
well and produces plausible but shaky text for anything else. More examples
(`/teach`, or editing `data/corpus.txt` and retraining) is how it improves.

## 3. Chat

```bash
python chat.py
```

```
You: What is your name?
Bot: My name is Tiny. I am a very small language model.
```

Options: `--temperature 0.8` (lower is safer, higher is more random) and
`--top-k 20`.

Notes on how it behaves:

- It sees **one message at a time** with no memory of earlier turns.
- It is **case- and spelling-sensitive**, because it reads characters. `Hello` and
  `hello` look different to it.
- The context window is 128 characters, so keep messages short.

## 4. Teach it: `/teach` and `/retrain`

In the chat:

```
You: /teach
  Prompt (what the user says): Who is your favorite programmer?
  Ideal reply (what the bot should say): Ada Lovelace, the first person to write an algorithm for a machine.
  Saved to the corpus. Type /retrain to make the model learn it.
You: /retrain
  ... fine-tuning log ...
  Model reloaded. Try asking it what you taught.
You: Who is your favorite programmer?
Bot: Ada Lovelace, the first person to write an algorithm for a machine.
```

What happens behind the scenes:

1. `/teach` appends `User: ...` / `Bot: ...` to `data/corpus.txt` and to `data/taught.txt`.
   You can teach several examples before retraining.
2. `/retrain` fine-tunes the saved model for `fine_tune_iters` steps at the lower
   `fine_tune_lr`. It trains on the whole corpus, plus `taught_oversample` extra
   copies of `data/taught.txt` so new examples are learned quickly. It then saves
   `checkpoints/model.pt` and reloads it in the running chat.
3. Characters outside the vocabulary (anything beyond printable ASCII that was not
   in the original corpus) become `<unk>` and show as `?`. The vocabulary is fixed
   after the first training run. To use new characters, add them to the corpus and
   run `python train.py` from scratch.

If a taught reply is not picked up after one `/retrain`, run it again, or teach a
few paraphrases of the same question (the model matches wording closely).

### Learn from Wikipedia: `/learn <topic>`

```
You: /learn black holes
  Searching Wikipedia for 'black holes'...
  Found:    Black hole
  Question: What is Black hole?
  Answer:   A black hole is a region of spacetime where gravity is so strong that nothing can escape it.
  Save this example? [y]es / [n]o / [e]dit (reword it): e
  Question [What is Black hole?]: What is a black hole?
  Answer [A black hole is a region of spacetime where gravity is so strong that nothing can escape it.]:
  Saved to the corpus. Type /retrain to make the model learn it.
```

(The wording above is illustrative; the real answer comes from Wikipedia.)

What it does: searches Wikipedia, takes the best matching article's summary, keeps the
**first sentence** (cleaned to plain ASCII, with bracketed asides and `[1]` marks removed,
trimmed to about 200 characters), and offers it as a `User: ...` / `Bot: ...` example.
Nothing is saved until you answer `y` or `e`, and the model does not change until you
run `/retrain`, exactly like `/teach`.

- It needs internet access on the machine running `chat.py`. It needs no extra packages.
- Before first use, open `wiki.py` and put your own contact (an email or project URL)
  into `USER_AGENT`; Wikimedia asks every program to identify itself.
- Check the preview. The search can pick the wrong article, long sentences get trimmed
  at a comma and can read oddly, and the default question is always "What is ...?", so
  use `e` to change it to "Who is ...?" and so on. Pressing Enter at an edit prompt keeps
  the suggestion in brackets.
- Ambiguous pages ("Mercury may refer to...") are skipped automatically, and the next
  search result is tried instead.
- Wikipedia text is licensed CC BY-SA. Keep that in mind if you share `data/corpus.txt`
  or a model trained on it.

Other commands: `/help`, `/quit` (or Ctrl+D).

## 5. Tuning for your machine

Edit `config.py`:

- Too slow? Lower `n_embd` (try 64), `n_layer` (2) or `batch_size` (8).
  Limiting threads can help on shared servers: `OMP_NUM_THREADS=2 python train.py`.
- Want a bigger model? Raise `n_embd`, `n_layer` and `block_size`, and give it
  more data; a bigger model on this little text will only memorise harder.
- Changed the model shape? Train from scratch again (`python train.py`), since an
  old checkpoint no longer matches. Plain `--resume` always uses the shape stored
  in the checkpoint, not the values in `config.py`.

## 6. Reading the code

Suggested order: `config.py` → `tokenizer.py` → `model.py` (bottom-up: attention,
MLP, block, GPT, then `generate`) → `train.py` → `chat.py`.
