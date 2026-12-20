"""
chat.py -- talk to the model in the terminal.

    python chat.py

Commands inside the chat:
    /teach          give the bot a new example (a prompt and the reply you want)
    /learn <topic>  look the topic up on Wikipedia and offer it as a new example
    /retrain        quick fine-tune on the corpus, then reload the new weights
    /help           list commands
    /quit           leave (Ctrl+D works too)

The model sees one message at a time, wrapped in the same format as the corpus:

    User: <what you typed>
    Bot: <it continues from here, and stops at the first newline>
"""

import argparse
import os
import sys
from dataclasses import replace

import torch

from config import Config
from model import load_checkpoint
from tokenizer import CharTokenizer
from train import train_model
from wiki import WikiError, lookup

HELP = """Commands:
  /teach          add a new example (prompt + ideal reply) to the corpus
  /learn <topic>  look a topic up on Wikipedia and offer it as a new example
  /retrain        fine-tune on the corpus, then reload the updated model
  /help           show this help
  /quit           leave (Ctrl+D also works)"""


def build_prompt(user_text):
    """Exactly the layout used in data/corpus.txt, stopping right where the bot starts."""
    return f"User: {user_text}\nBot: "


def clean_line(text):
    """Collapse all whitespace (including newlines) so one example is always two lines."""
    return " ".join(text.split())


def generate_reply(model, tok, cfg, user_text, temperature, top_k, max_new_tokens=250):
    ids = tok.encode(build_prompt(user_text))
    idx = torch.tensor([ids], dtype=torch.long, device=cfg.device)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_token=tok.stoi.get("\n"),     # a newline means the bot's line is finished
    )
    new_ids = out[0, len(ids):].tolist()   # drop the prompt, keep only what the model wrote
    return tok.decode(new_ids).split("\n")[0].strip()


def append_example(path, prompt, reply):
    """Append 'User: ...\\nBot: ...\\n\\n' to a file, keeping a blank line between examples."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    existing = ""
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            existing = f.read()
    # Make sure the file currently ends with a blank line before we add to it.
    padding = ""
    if existing and not existing.endswith("\n\n"):
        padding = "\n" if existing.endswith("\n") else "\n\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{padding}User: {prompt}\nBot: {reply}\n\n")


def save_example(cfg, tok, prompt, reply):
    """Write one example to data/corpus.txt and data/taught.txt (used by /teach and /learn)."""
    odd = tok.unknown_chars(prompt + reply)
    if odd:
        print(f"  Note: these characters are not in the vocabulary and will become '?': {''.join(odd)}")
    append_example(cfg.corpus_path, prompt, reply)
    append_example(cfg.taught_path, prompt, reply)
    print("  Saved to the corpus. Type /retrain to make the model learn it.")


def teach(cfg, tok):
    """Ask for a prompt and an ideal reply, then save them. Returns 1 if saved, else 0."""
    prompt = clean_line(input("  Prompt (what the user says): "))
    reply = clean_line(input("  Ideal reply (what the bot should say): "))
    if not prompt or not reply:
        print("  Cancelled: both a prompt and a reply are needed.")
        return 0
    save_example(cfg, tok, prompt, reply)
    return 1


def learn(cfg, tok, topic):
    """Look `topic` up on Wikipedia, show what was found, and save it if you agree.

    Nothing is saved until you say yes, and the model itself does not change until
    you also run /retrain. Returns 1 if an example was saved, else 0.
    """
    topic = clean_line(topic) or clean_line(input("  Topic to look up: "))
    if not topic:
        print("  Cancelled.")
        return 0

    print(f"  Searching Wikipedia for '{topic}'...")
    try:
        title, answer = lookup(topic)
    except WikiError as e:
        print(f"  {e}")
        return 0

    question = f"What is {title}?"       # you can reword it below, e.g. "Who is ...?"
    print(f"  Found:    {title}")
    print(f"  Question: {question}")
    print(f"  Answer:   {answer}")
    choice = input("  Save this example? [y]es / [n]o / [e]dit (reword it): ").strip().lower()

    if choice in ("e", "edit"):
        # Pressing Enter keeps the suggestion shown in brackets.
        question = clean_line(input(f"  Question [{question}]: ")) or question
        answer = clean_line(input(f"  Answer [{answer}]: ")) or answer
    elif choice not in ("y", "yes"):
        print("  Not saved.")
        return 0

    save_example(cfg, tok, question, answer)
    return 1


def load_model(cfg):
    model, _ = load_checkpoint(cfg.model_path, cfg.device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Chat with the tiny model.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--ckpt-dir", default=None, help="folder holding model.pt and tokenizer.json")
    args = parser.parse_args()

    cfg = Config()
    if args.ckpt_dir:
        cfg = replace(cfg, checkpoint_dir=args.ckpt_dir)

    if not (os.path.exists(cfg.model_path) and os.path.exists(cfg.tokenizer_path)):
        print("No trained model found. Train one first:  python train.py")
        sys.exit(1)

    tok = CharTokenizer.load(cfg.tokenizer_path)
    model = load_model(cfg)
    taught_since_retrain = 0

    print("Tiny chat is ready. Type /help for commands.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not text:
            continue

        if text in ("/quit", "/exit", "quit", "exit"):
            print("Bye!")
            break
        elif text == "/help":
            print(HELP)
        elif text == "/teach":
            try:
                taught_since_retrain += teach(cfg, tok)
            except (EOFError, KeyboardInterrupt):
                print("\n  Cancelled.")
        elif text == "/learn" or text.startswith("/learn "):
            try:
                taught_since_retrain += learn(cfg, tok, text[len("/learn"):])
            except (EOFError, KeyboardInterrupt):
                print("\n  Cancelled.")
        elif text == "/retrain":
            if taught_since_retrain == 0:
                print("  (Nothing new was taught this session; fine-tuning on the current corpus anyway.)")
            try:
                train_model(cfg, resume=True)
                model = load_model(cfg)        # reload the weights that were just saved
                taught_since_retrain = 0
                print("  Model reloaded. Try asking it what you taught.")
            except KeyboardInterrupt:
                print("\n  Retrain cancelled.")
            except Exception as e:             # keep the chat alive whatever goes wrong
                print(f"  Retrain failed: {e}")
        elif text.startswith("/"):
            print("  Unknown command. Type /help.")
        else:
            reply = generate_reply(model, tok, cfg, clean_line(text), args.temperature, args.top_k)
            print(f"Bot: {reply}")


if __name__ == "__main__":
    main()
