"""Step 1 of experiment 1 (docs/experiments.md): continue MuRIL's pretraining on real Tanglish.

Reads the DravidianCodeMix zip, keeps Tamil-English comments written mostly in Latin
letters, and trains MuRIL's masked-word objective on them for one pass. Labels in the
dataset are ignored. Saves an encoder that train.py can fine-tune:

    python src/adapt.py --zip DravidianCodeMix-2020.zip --out adapted
    python src/train.py --model adapted --name finetune_muril_tanglish_adapted
"""
import argparse
import csv
import io
import json
import random
import re
import statistics
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import torch
from transformers import (AutoModel, AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          get_linear_schedule_with_warmup)

from build_dataset import ROOT
from evaluate import extra_test_sets, load_challenge, load_jsonl, norm_text, write_result

URL_OR_MENTION = re.compile(r"https?://\S+|www\.\S+|@\w+|#\w+")


def notice(title: str, message: str) -> None:
    print(f"::notice title={title}::{message}", flush=True)


def latin_comment(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 8:
        return False
    return sum(c.isascii() for c in letters) / len(letters) >= 0.95 and 3 <= len(text.split()) <= 60


def tamil_comments(zip_path: Path) -> Dict:
    """Every comment in the Tamil files of the zip: the longest field of each row is the comment."""
    found, files = [], []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            low = name.lower()
            if "tamil" not in low or not low.endswith((".tsv", ".csv", ".txt")) or "__macosx" in low:
                continue
            raw = z.read(name).decode("utf-8", errors="replace")
            delimiter = "\t" if low.endswith(".tsv") or raw.count("\t") > raw.count(",") else ","
            rows = list(csv.reader(io.StringIO(raw), delimiter=delimiter))
            files.append({"file": name, "rows": len(rows)})
            found += [max(row, key=len) for row in rows if row]
    return {"files": files, "comments": found}


def pick_comments(comments: List[str], n: int, held_out: int, seed: int, exclude: set) -> Dict:
    seen, kept = set(), []
    for c in comments:
        c = " ".join(URL_OR_MENTION.sub(" ", c).split())
        key = norm_text(c)
        if latin_comment(c) and key not in seen and key not in exclude:
            seen.add(key)
            kept.append(c)
    random.Random(seed).shuffle(kept)
    if len(kept) < n + held_out:
        raise SystemExit(f"only {len(kept)} usable comments, need {n + held_out}")
    return {"usable": len(kept), "train": kept[:n], "held_out": kept[n:n + held_out]}


def masked_loss(model, batch: Dict) -> torch.Tensor:
    """Cross-entropy on the masked positions only, so the 197k-word output layer runs on
    15% of the tokens instead of all of them."""
    labels = batch.pop("labels")
    hidden = model.bert(**batch).last_hidden_state
    where = labels != -100
    logits = model.cls(hidden[where])
    return torch.nn.functional.cross_entropy(logits, labels[where])


@torch.no_grad()
def held_out_loss(model, tokenizer, texts: List[str], max_len: int) -> float:
    model.eval()
    collator = DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15)
    torch.manual_seed(0)  # the same masks before and after training
    losses = []
    for start in range(0, len(texts), 32):
        enc = tokenizer(texts[start:start + 32], truncation=True, max_length=max_len)
        batch = collator([{k: enc[k][i] for k in enc} for i in range(len(enc["input_ids"]))])
        losses.append(masked_loss(model, dict(batch)).item())
    return round(statistics.mean(losses), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--base", default="google/muril-base-cased")
    parser.add_argument("--out", default="adapted")
    parser.add_argument("--comments", type=int, default=12000)
    parser.add_argument("--held-out", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    ours = [r["text"] for r in load_jsonl(ROOT / "data" / "train.jsonl") + load_jsonl(ROOT / "data" / "val.jsonl")]
    ours += [r["text"] for r in load_challenge()] + [r["text"] for rows in extra_test_sets().values() for r in rows]
    source = tamil_comments(Path(args.zip))
    data = pick_comments(source["comments"], args.comments, args.held_out, args.seed, {norm_text(t) for t in ours})
    notice("Tanglish comments", json.dumps({"files": source["files"], "rows_read": len(source["comments"]),
                                            "usable": data["usable"], "train": len(data["train"]),
                                            "examples": data["train"][:3]}, ensure_ascii=False))

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model, info = AutoModelForMaskedLM.from_pretrained(args.base, output_loading_info=True)
    if any(k.startswith("cls.") for k in info.get("missing_keys", [])):
        raise SystemExit(f"the base model has no masked-word head: {info['missing_keys'][:10]}")
    model.bert.embeddings.word_embeddings.weight.requires_grad = False  # also freezes the tied output words

    before = held_out_loss(model, tokenizer, data["held_out"], args.max_len)
    print(f"held-out masked-word loss before: {before}", flush=True)

    collator = DataCollatorForLanguageModeling(tokenizer, mlm_probability=0.15)
    enc = tokenizer(data["train"], truncation=True, max_length=args.max_len)
    examples = [{k: enc[k][i] for k in enc} for i in range(len(data["train"]))]
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    steps = args.epochs * -(-len(examples) // args.batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    start, step, losses = time.time(), 0, []
    for epoch in range(args.epochs):
        model.train()
        random.Random(args.seed + epoch).shuffle(examples)
        for i in range(0, len(examples), args.batch_size):
            loss = masked_loss(model, dict(collator(examples[i:i + args.batch_size])))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps}: loss {statistics.mean(losses[-50:]):.4f}  "
                      f"{round(time.time() - start)} s", flush=True)

    after = held_out_loss(model, tokenizer, data["held_out"], args.max_len)
    minutes = round((time.time() - start) / 60, 1)
    print(f"held-out masked-word loss after: {after} ({minutes} min)", flush=True)

    # The masked-word model has no pooler, which classification uses: keep MuRIL's own.
    encoder = AutoModel.from_pretrained(args.base)
    missing, unexpected = encoder.load_state_dict(model.bert.state_dict(), strict=False)
    if unexpected or any(not k.startswith("pooler.") for k in missing):
        raise SystemExit(f"encoder weights did not line up: missing {missing[:5]}, unexpected {unexpected[:5]}")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    encoder.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)

    summary = {"base_model": args.base, "data": "DravidianCodeMix Tamil-English comments (CC BY 4.0), labels ignored",
               "files": source["files"], "usable_comments": data["usable"], "train_comments": len(data["train"]),
               "held_out_comments": len(data["held_out"]),
               "settings": {k: getattr(args, k) for k in ("epochs", "lr", "batch_size", "max_len", "seed")},
               "held_out_masked_loss_before": before, "held_out_masked_loss_after": after,
               "train_minutes": minutes, "steps": step}
    write_result("adapt_tanglish", summary)
    notice("Adaptation", json.dumps({k: summary[k] for k in ("usable_comments", "held_out_masked_loss_before",
                                                             "held_out_masked_loss_after", "train_minutes")}))


if __name__ == "__main__":
    main()
