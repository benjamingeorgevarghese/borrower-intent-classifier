"""Fine-tune a multilingual encoder to label borrower replies.

The default model is MuRIL (google/muril-base-cased), which Google trained on
17 Indian languages and on their Latin-letter transliterations, the way
Hinglish and Tanglish are typed. A plain PyTorch loop keeps every step visible:
tokenise each batch, forward, loss, backward, step; after each epoch, score
the validation set and keep the best epoch.

    python src/train.py                                  # MuRIL, 3 seeds
    python src/train.py --model xlm-roberta-base --seeds 13
    python src/train.py --smoke                          # tiny model, no download; used by the tests
"""
import argparse
import copy
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from baseline import make_model as make_tfidf
from build_dataset import LABELS, ROOT
from evaluate import (confidence_table, extra_test_sets, load_challenge, load_jsonl, mistakes, score,
                      write_result)

LABEL_TO_ID = {label: i for i, label in enumerate(LABELS)}


def notice(title: str, message: str) -> None:
    """On GitHub Actions, show progress as an annotation on the run while it is still going."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::notice title={title}::{message}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def smoke_model_and_tokenizer(texts: List[str]):
    """A tiny BERT with a tokenizer trained here, so tests need no download."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=600, special_tokens=specials))
    cls_id, sep_id = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")
    config = BertConfig(vocab_size=tok.get_vocab_size(), hidden_size=32, num_hidden_layers=2,
                        num_attention_heads=2, intermediate_size=64, max_position_embeddings=128,
                        num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_TO_ID)
    return BertForSequenceClassification(config), tokenizer


def load_model_and_tokenizer(name: str):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_TO_ID,
        output_loading_info=True)
    # Only the new classification head should be missing. Anything else means the
    # pretrained weights did not load and the model would train from scratch.
    missing = [k for k in info.get("missing_keys", []) if not k.startswith("classifier")]
    notice("weights loaded", json.dumps({"missing_besides_head": missing[:20],
                                         "unexpected": list(info.get("unexpected_keys", []))[:20]}))
    return model, tokenizer


def unknown_token_share(tokenizer, rows: List[Dict]) -> float:
    ids = tokenizer([r["text"] for r in rows], truncation=True, max_length=64)["input_ids"]
    total = sum(len(x) for x in ids)
    return round(sum(x.count(tokenizer.unk_token_id) for x in ids) / total, 4) if total else 0.0


def batches(rows: List[Dict], tokenizer, max_len: int, batch_size: int, shuffle: bool, seed: int):
    def collate(chunk):
        enc = tokenizer([r["text"] for r in chunk], padding=True, truncation=True,
                        max_length=max_len, return_tensors="pt")
        if "label" in chunk[0]:
            enc["labels"] = torch.tensor([LABEL_TO_ID[r["label"]] for r in chunk])
        return enc
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=gen)


@torch.no_grad()
def predict_proba(model, tokenizer, rows: List[Dict], max_len: int, batch_size: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for batch in batches(rows, tokenizer, max_len, batch_size, shuffle=False, seed=0):
        batch.pop("labels", None)
        out.append(model(**batch).logits.softmax(-1).numpy())
    return np.concatenate(out)


def predict(model, tokenizer, rows: List[Dict], max_len: int) -> List[str]:
    return to_labels(predict_proba(model, tokenizer, rows, max_len))


def to_labels(probs: np.ndarray) -> List[str]:
    return [LABELS[i] for i in probs.argmax(-1)]


def tfidf_proba(tfidf, rows: List[Dict]) -> np.ndarray:
    """TF-IDF probabilities with columns in LABELS order."""
    p = tfidf.predict_proba([r["text"] for r in rows])
    out = np.zeros((len(rows), len(LABELS)))
    for j, label in enumerate(tfidf.classes_):
        out[:, LABELS.index(label)] = p[:, j]
    return out


def scored(rows: List[Dict], probs: np.ndarray) -> Dict:
    pred = to_labels(probs)
    result = score([r["label"] for r in rows], pred, [r["lang"] for r in rows])
    result["mistakes"] = mistakes(rows, pred)
    return result


@torch.no_grad()
def latency_ms(model, tokenizer, rows: List[Dict], max_len: int, n: int = 50) -> float:
    """Median time to label one reply on its own, as the voice agent would."""
    model.eval()
    times = []
    for r in rows[:n]:
        enc = tokenizer([r["text"]], truncation=True, max_length=max_len, return_tensors="pt")
        start = time.perf_counter()
        model(**enc)
        times.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(times), 1)


def train_one(args, seed: int, train, val, challenge, tfidf) -> Dict:
    set_seed(seed)
    if args.smoke:
        model, tokenizer = smoke_model_and_tokenizer([r["text"] for r in train])
    else:
        model, tokenizer = load_model_and_tokenizer(args.model)

    if seed == args.seeds[0]:
        sample = tokenizer.tokenize(train[0]["text"])
        notice("tokenizer", json.dumps({"unknown_share": unknown_token_share(tokenizer, train),
                                        "example": train[0]["text"], "tokens": sample[:20]}, ensure_ascii=False))
    if args.freeze_embeddings:
        # The word-embedding table is most of MuRIL's weights (197k words x 768).
        # Freezing it keeps what pretraining learned about rare words and makes each step cheaper.
        model.base_model.embeddings.word_embeddings.weight.requires_grad = False

    loader = batches(train, tokenizer, args.max_len, args.batch_size, shuffle=True, seed=seed)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n else decay).append(p)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1, best_state, history = -1.0, None, []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            losses.append(loss.item())
        val_pred = predict(model, tokenizer, val, args.max_len)
        val_f1 = score([r["label"] for r in val], val_pred, [r["lang"] for r in val])["macro_f1"]
        history.append({"epoch": epoch, "train_loss": round(statistics.mean(losses), 4), "val_macro_f1": val_f1})
        print(f"seed {seed} epoch {epoch}: loss {history[-1]['train_loss']:.4f}  val macro F1 {val_f1:.4f}", flush=True)
        notice(f"seed {seed} epoch {epoch}", f"{json.dumps(history[-1])} after {round(time.time() - start)} s")
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    run = {"seed": seed, "train_seconds": round(time.time() - start), "epochs": history,
           "best_epoch": max(history, key=lambda h: h["val_macro_f1"])["epoch"]}
    sets = [("val", val), ("challenge", challenge), *args.extra.items()]
    probs = {name: predict_proba(model, tokenizer, rows, args.max_len) for name, rows in sets}
    for name, rows in sets:
        run[name] = scored(rows, probs[name])

    # Ensemble: average the fine-tuned model's probabilities with the TF-IDF
    # baseline's. The weight is picked on validation only, then applied to the rest.
    tf = {name: tfidf_proba(tfidf, rows) for name, rows in sets}
    best_w = max((0.25, 0.5, 0.75), key=lambda w: scored(val, w * probs["val"] + (1 - w) * tf["val"])["macro_f1"])
    run["ensemble_weight_on_finetuned"] = best_w
    run["ensemble"] = {name: scored(rows, best_w * probs[name] + (1 - best_w) * tf[name]) for name, rows in sets}
    run["finetuned_confidence"] = {
        name: confidence_table([r["label"] for r in rows], probs[name]) for name, rows in sets}
    run["ensemble_confidence"] = {
        name: confidence_table([r["label"] for r in rows], best_w * probs[name] + (1 - best_w) * tf[name])
        for name, rows in sets}
    run["latency_ms_cpu_one_reply"] = latency_ms(model, tokenizer, challenge, args.max_len)
    run["parameters_millions"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    return {"run": run, "model": model, "tokenizer": tokenizer}


def average_confidence(runs: List[Dict], key: str = "ensemble_confidence") -> Dict:
    """Mean over seeds: share of replies at or above each confidence, and accuracy on those.
    A seed with no reply above a threshold has no accuracy there, so it is left out of that mean."""
    out = {}
    for name, rows in runs[0][key].items():
        table = []
        for i, row in enumerate(rows):
            per_seed = [r[key][name][i] for r in runs]
            accs = [c["accuracy_when_sure"] for c in per_seed if c["accuracy_when_sure"] is not None]
            table.append({"threshold": row["threshold"],
                          "coverage": round(statistics.mean(c["coverage"] for c in per_seed), 4),
                          "accuracy_when_sure": round(statistics.mean(accs), 4) if accs else None,
                          "seeds_with_replies": len(accs)})
        out[name] = table
    return out


def mean_std(values: List[float]) -> Dict:
    return {"mean": round(statistics.mean(values), 4),
            "std": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "runs": values}


def model_card(summary: Dict) -> str:
    c = summary["challenge_macro_f1"]
    return f"""---
language: [en, hi, ta]
license: apache-2.0
base_model: {summary['base_model']}
pipeline_tag: text-classification
---
# Borrower reply intent classifier

Labels a borrower's reply to an EMI reminder, in English, Hinglish or Tanglish,
with one of: {', '.join(LABELS)}.

Fine-tuned from `{summary['base_model']}` on {summary['train_rows']} synthetic replies.
Challenge set macro F1: {c['mean']} (std {c['std']} over {len(c['runs'])} seeds).
The training and challenge sets are synthetic; see the project repository for
how they were made and what that means for these numbers.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="google/muril-base-cased")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[13, 21, 42])
    parser.add_argument("--name", default=None, help="results file name (default from the model)")
    parser.add_argument("--save-dir", default=None, help="save the best run's model here")
    parser.add_argument("--push-to-hub", default=None, help="Hugging Face repo id; needs HF_TOKEN")
    parser.add_argument("--smoke", action="store_true", help="tiny model and data, for tests")
    args = parser.parse_args()

    train = load_jsonl(ROOT / "data" / "train.jsonl")
    val = load_jsonl(ROOT / "data" / "val.jsonl")
    challenge = load_challenge()
    args.extra = {} if args.smoke else extra_test_sets([r["text"] for r in train + val])
    if args.smoke:
        train, val, challenge = train[:64], val[:24], challenge[:24]
        args.epochs, args.seeds, args.model = 1, args.seeds[:1], "smoke-tiny-bert"

    tfidf = make_tfidf().fit([r["text"] for r in train], [r["label"] for r in train])
    results = []
    for seed in args.seeds:
        results.append(train_one(args, seed, train, val, challenge, tfidf))
        run = results[-1]["run"]
        notice(f"seed {seed} done", json.dumps({"val": run["val"]["macro_f1"], "challenge": run["challenge"]["macro_f1"],
                                                "ensemble_challenge": run["ensemble"]["challenge"]["macro_f1"],
                                                "by_lang": run["challenge"]["macro_f1_by_lang"],
                                                "minutes": round(run["train_seconds"] / 60, 1)}))
    runs = [r["run"] for r in results]
    best = max(results, key=lambda r: r["run"]["val"]["macro_f1"])

    summary = {
        "base_model": args.model,
        "train_rows": len(train),
        "settings": {k: getattr(args, k) for k in ("epochs", "lr", "batch_size", "max_len", "seeds", "freeze_embeddings")},
        "val_macro_f1": mean_std([r["val"]["macro_f1"] for r in runs]),
        "challenge_macro_f1": mean_std([r["challenge"]["macro_f1"] for r in runs]),
        "ensemble_val_macro_f1": mean_std([r["ensemble"]["val"]["macro_f1"] for r in runs]),
        "ensemble_challenge_macro_f1": mean_std([r["ensemble"]["challenge"]["macro_f1"] for r in runs]),
        "ensemble_challenge_macro_f1_by_lang": {
            lang: mean_std([r["ensemble"]["challenge"]["macro_f1_by_lang"][lang] for r in runs])["mean"]
            for lang in runs[0]["challenge"]["macro_f1_by_lang"]},
        "ensemble_weights": [r["ensemble_weight_on_finetuned"] for r in runs],
        "finetuned_confidence": average_confidence(runs, "finetuned_confidence"),
        "ensemble_confidence": average_confidence(runs),
        "challenge_macro_f1_by_lang": {
            lang: mean_std([r["challenge"]["macro_f1_by_lang"][lang] for r in runs])["mean"]
            for lang in runs[0]["challenge"]["macro_f1_by_lang"]},
        **{f"{name}_macro_f1": mean_std([r[name]["macro_f1"] for r in runs]) for name in args.extra},
        **{f"ensemble_{name}_macro_f1": mean_std([r["ensemble"][name]["macro_f1"] for r in runs]) for name in args.extra},
        "latency_ms_cpu_one_reply": statistics.median(r["latency_ms_cpu_one_reply"] for r in runs),
        "train_minutes_per_seed": round(statistics.mean(r["train_seconds"] for r in runs) / 60, 1),
        "parameters_millions": runs[0]["parameters_millions"],
        "runs": runs,
    }
    name = args.name or ("smoke" if args.smoke else "finetune_" + args.model.split("/")[-1])
    path = write_result(name, summary)
    print(f"wrote {path}")
    print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "runs"}), flush=True)

    if args.save_dir or args.push_to_hub:
        save_dir = Path(args.save_dir or ROOT / "model")
        best["model"].save_pretrained(save_dir)
        best["tokenizer"].save_pretrained(save_dir)
        import joblib
        joblib.dump(tfidf, save_dir / "tfidf.joblib")
        (save_dir / "ensemble.json").write_text(json.dumps(
            {"weight_on_finetuned": best["run"]["ensemble_weight_on_finetuned"], "labels": LABELS}), encoding="utf-8")
        (save_dir / "README.md").write_text(model_card(summary), encoding="utf-8")
        print(f"saved the best run to {save_dir}")
        if args.push_to_hub:
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(args.push_to_hub, exist_ok=True)
            api.upload_folder(folder_path=str(save_dir), repo_id=args.push_to_hub)
            print(f"published to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
