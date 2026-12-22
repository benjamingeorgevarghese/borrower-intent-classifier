"""Turn the seed replies (written by Claude) into train and validation files.

Each seed sentence is filled in (dates, amounts, how people address the caller)
and copied with small changes people make when typing: lower case, no
punctuation, short forms, a filler word, a slip of the finger.

The split is by seed sentence, not by row: every copy of a sentence lands on
the same side, so the validation score is not inflated by near-duplicates of
training rows.

    python src/build_dataset.py
"""
import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seed"

LABELS = [
    "promise_to_pay",
    "already_paid",
    "financial_hardship",
    "refuses_to_pay",
    "dispute",
    "wrong_person",
    "call_back_later",
    "asks_for_details",
]
LANGS = ["en", "hinglish", "tanglish"]

DATES = {
    "en": ["the 5th", "Friday", "the 10th", "next Monday", "the 15th", "month end",
           "the 1st", "Saturday", "the 20th", "next Wednesday"],
    "hinglish": ["5 tarikh", "Friday", "10 tarikh", "agle Monday", "15 tarikh",
                 "mahine ke end", "1 tarikh", "Saturday", "20 tarikh", "agle Wednesday"],
    "tanglish": ["5th", "Friday", "10th date", "next Monday", "15th", "month end",
                 "1st", "Saturday", "20th", "next Wednesday"],
}
AMOUNTS = ["₹2,500", "Rs 3200", "4800", "₹5,150", "6k", "Rs. 12,000", "3,999", "₹7,250"]
HONORIFICS = {
    "en": ["sir", "madam", "", "bro", "ma'am"],
    "hinglish": ["sir", "madam", "ji", "bhaiya", "", "didi"],
    "tanglish": ["sir", "madam", "anna", "akka", "", "bro"],
}
FILLERS = {
    "en": ["ok", "hmm", "yes", "see", "listen", "hello"],
    "hinglish": ["haan", "acha", "dekho", "suniye", "arre", "ok"],
    "tanglish": ["seri", "aama", "paarunga", "ok", "hmm", "inga paarunga"],
}
SHORT_FORMS = {
    "en": {"please": "pls", "you": "u", "your": "ur", "tomorrow": "tmrw", "already": "alrdy",
           "right now": "rn", "message": "msg"},
    "hinglish": {"nahi": "nhi", "hai": "h", "paise": "pese", "kar dunga": "kr dunga",
                 "please": "plz", "kya": "kya", "mein": "me"},
    "tanglish": {"naalaikku": "nalaiku", "illa": "ila", "pannunga": "panunga",
                 "kattiten": "katiten", "please": "pls", "ippo": "ipo"},
}


def load_seeds(seed_dir: Path = SEED_DIR) -> List[Dict]:
    """One dict per seed sentence: label, lang, text and a stable group id."""
    seeds = []
    for label in LABELS:
        data = yaml.safe_load((seed_dir / f"{label}.yaml").read_text(encoding="utf-8"))
        if data.get("label") != label:
            raise ValueError(f"{label}.yaml says label {data.get('label')!r}")
        for lang in LANGS:
            for i, text in enumerate(data.get(lang) or []):
                seeds.append({"label": label, "lang": lang, "text": str(text),
                              "group": f"{label}/{lang}/{i}"})
    return seeds


def fill(text: str, lang: str, rng: random.Random) -> str:
    text = text.replace("{date}", rng.choice(DATES[lang]))
    text = text.replace("{amount}", rng.choice(AMOUNTS))
    text = text.replace("{hon}", rng.choice(HONORIFICS[lang]))
    text = re.sub(r"\s+([,.?!])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _typo(text: str, rng: random.Random) -> str:
    words = text.split()
    long_ones = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
    if not long_ones:
        return text
    i = rng.choice(long_ones)
    w = words[i]
    j = rng.randrange(1, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


def roughen(text: str, lang: str, rng: random.Random) -> str:
    """Make one typed-on-a-phone version of a filled sentence."""
    if rng.random() < 0.6:
        text = text.lower()
    if rng.random() < 0.5:
        text = re.sub(r"[.,!?;:\"]", "", text)
    if rng.random() < 0.5:
        for long, short in SHORT_FORMS[lang].items():
            text = re.sub(rf"\b{re.escape(long)}\b", short, text, flags=re.IGNORECASE)
    if rng.random() < 0.3:
        text = f"{rng.choice(FILLERS[lang])} {text}"
    if rng.random() < 0.25:
        text = _typo(text, rng)
    return re.sub(r"\s{2,}", " ", text).strip()


def expand(seed: Dict, copies: int, rng: random.Random) -> Iterable[Dict]:
    seen = set()
    versions = [fill(seed["text"], seed["lang"], rng)]
    versions += [roughen(fill(seed["text"], seed["lang"], rng), seed["lang"], rng) for _ in range(copies)]
    for text in versions:
        if text and text.lower() not in seen:
            seen.add(text.lower())
            yield {"text": text, "label": seed["label"], "lang": seed["lang"], "group": seed["group"]}


def split_groups(seeds: List[Dict], val_share: float, rng: random.Random):
    """Send a share of each label and language's seed sentences to validation."""
    train, val = [], []
    for label in LABELS:
        for lang in LANGS:
            bucket = [s for s in seeds if s["label"] == label and s["lang"] == lang]
            rng.shuffle(bucket)
            n_val = max(1, round(len(bucket) * val_share))
            val += bucket[:n_val]
            train += bucket[n_val:]
    return train, val


def build(copies: int = 4, val_share: float = 0.2, seed: int = 13):
    rng = random.Random(seed)
    seeds = load_seeds()
    train_seeds, val_seeds = split_groups(seeds, val_share, rng)
    train = [row for s in train_seeds for row in expand(s, copies, rng)]
    val = [row for s in val_seeds for row in expand(s, copies, rng)]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def write_jsonl(rows: List[Dict], path: Path) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copies", type=int, default=4, help="rough copies per seed sentence")
    parser.add_argument("--val-share", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    train, val = build(args.copies, args.val_share, args.seed)
    write_jsonl(train, ROOT / "data" / "train.jsonl")
    write_jsonl(val, ROOT / "data" / "val.jsonl")
    print(f"train: {len(train)} rows from {len({r['group'] for r in train})} seed sentences")
    print(f"val:   {len(val)} rows from {len({r['group'] for r in val})} seed sentences")


if __name__ == "__main__":
    main()
