"""
tokenizer.py -- a character-level tokenizer with zero dependencies.

A neural network only understands numbers, so we need a reversible mapping
between text and integers. The simplest possible scheme: give every distinct
character its own integer id.

    "hi"  ->  [58, 59]   (ids depend on the vocabulary)
    [58, 59]  ->  "hi"

Id 0 is always the special token "<unk>" ("unknown"). Any character that is not
in the vocabulary is encoded as 0 instead of crashing. When decoding, id 0 is
shown as "?".
"""

import json
import os


class CharTokenizer:
    UNK = "<unk>"
    UNK_DISPLAY = "?"          # how <unk> is shown when we turn ids back into text

    def __init__(self):
        self.itos = [self.UNK]             # id -> token   (list index is the id)
        self.stoi = {self.UNK: 0}          # token -> id

    # ------------------------------------------------------------ vocabulary
    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def add_text(self, text: str) -> int:
        """Add every character in `text` that we have not seen yet.

        Returns how many new characters were added. Only call this BEFORE
        training a model: the embedding table is sized from the vocabulary, so
        growing it later would no longer match a saved checkpoint.
        """
        new_chars = sorted(set(text) - set(self.stoi))   # sorted -> same ids on every run
        for ch in new_chars:
            self.stoi[ch] = len(self.itos)
            self.itos.append(ch)
        return len(new_chars)

    def fit(self, text: str, include_ascii: bool = True) -> None:
        """Build a fresh vocabulary from `text`.

        With include_ascii=True we also reserve every printable ASCII character
        (and newline). That way, text you /teach later still tokenizes properly
        even if the letters or symbols never appeared in the seed corpus.
        """
        self.itos = [self.UNK]
        self.stoi = {self.UNK: 0}
        if include_ascii:
            self.add_text("".join(chr(c) for c in range(32, 127)) + "\n")
        self.add_text(text)

    # ----------------------------------------------------------- encode/decode
    def encode(self, text: str) -> list:
        """text -> list of ids. Unknown characters become id 0 (<unk>)."""
        unk_id = self.stoi[self.UNK]
        return [self.stoi.get(ch, unk_id) for ch in text]

    def decode(self, ids) -> str:
        """list of ids -> text. Id 0 is shown as '?'; out-of-range ids are skipped."""
        out = []
        for i in ids:
            if i == 0:
                out.append(self.UNK_DISPLAY)
            elif 0 < i < len(self.itos):
                out.append(self.itos[i])
        return "".join(out)

    def unknown_chars(self, text: str) -> list:
        """Characters in `text` that would be mapped to <unk>."""
        return sorted({ch for ch in text if ch not in self.stoi})

    # ------------------------------------------------------------- save/load
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=0)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        itos = data["itos"]
        if not itos or itos[0] != cls.UNK:
            raise ValueError(f"{path} is not a valid tokenizer file (id 0 must be {cls.UNK}).")
        tok = cls()
        tok.itos = list(itos)
        tok.stoi = {t: i for i, t in enumerate(tok.itos)}
        return tok
