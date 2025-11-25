import json
import argparse
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForTokenClassification
from labels import ID2LABEL, label_is_pii
import os
import re


# -------------------------------------------------------
# CONFIG: Precision-first thresholds
# -------------------------------------------------------
ENTITY_THRESHOLDS = {
    "CREDIT_CARD": 0.85,
    "PHONE": 0.60,
    "EMAIL": 0.60,
    "PERSON_NAME": 0.65,
    "DATE": 0.50,
    "CITY": 0.40,
    "LOCATION": 0.40,
}

DIGIT_WORDS = {
    "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine"
}


# -------------------------------------------------------
# Validators
# -------------------------------------------------------

def is_spoken_digit_seq(tokens):
    return all(w in DIGIT_WORDS for w in tokens)


# CREDIT CARD: numeric ≥15 digits OR ≥12 spoken tokens
def valid_credit_card(text):
    raw = text.lower().strip()
    digits = "".join(ch for ch in raw if ch.isdigit())
    tokens = raw.split()

    if len(digits) >= 15:     # numeric credit card
        return True

    if len(tokens) >= 12 and is_spoken_digit_seq(tokens):  # spoken credit card
        return True

    return False


# EMAIL validator: permissive but safe
def valid_email(text):
    t = text.lower().strip()

    # Spoken conversion
    t = t.replace(" underscore ", "_")
    t = t.replace(" dot ", ".")
    t = t.replace(" at ", "@")

    # Accept reasonable email patterns
    if "@" in t and "." in t:
        # Basic sanity check
        local, _, domain = t.partition("@")
        if len(local) >= 1 and len(domain) >= 3:
            return True

    # spoken style email ("name at gmail dot com")
    if " at " in text and " dot " in text:
        return True

    return False


# PHONE validator: numeric OR spoken OR mixed
def valid_phone(text):
    raw = text.lower().strip()
    digits = "".join(ch for ch in raw if ch.isdigit())
    tokens = raw.split()

    # numeric phone
    if len(digits) >= 7:
        return True

    # spoken phone
    if len(tokens) >= 6 and is_spoken_digit_seq(tokens):
        return True

    # mixed numeric + spoken
    if any(ch.isdigit() for ch in raw) and len(tokens) >= 4:
        return True

    return False


# PERSON_NAME validator: 2+ alphabetic tokens
def valid_person_name(text):
    parts = text.strip().split()
    if len(parts) < 2:
        return False
    joined = text.replace(" ", "")
    return joined.isalpha()


# -------------------------------------------------------
# BIO decoding with entity-specific filters
# -------------------------------------------------------
def decode_bio(text, offsets, label_ids, probs, default_conf=0.50):
    spans = []
    current_label = None
    current_start = None
    current_end = None

    for (start, end), lid, prob in zip(offsets, label_ids, probs):
        # skip special tokens
        if start == 0 and end == 0:
            continue

        label = ID2LABEL.get(int(lid), "O")

        # entity-specific confidence threshold
        if label != "O":
            ent_type = label.split("-", 1)[1]
            label_threshold = ENTITY_THRESHOLDS.get(ent_type, default_conf)
            if prob < label_threshold:
                label = "O"

        if label == "O":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
                current_label = None
            continue

        prefix, ent_type = label.split("-", 1)

        if prefix == "B":
            if current_label is not None:
                spans.append((current_start, current_end, current_label))
            current_label = ent_type
            current_start = start
            current_end = end

        elif prefix == "I":
            if current_label == ent_type:
                current_end = end
            else:
                if current_label is not None:
                    spans.append((current_start, current_end, current_label))
                current_label = ent_type
                current_start = start
                current_end = end

    if current_label is not None:
        spans.append((current_start, current_end, current_label))

    # ---------------------------------------------------
    # PRECISION-FIRST POST FILTERING
    # ---------------------------------------------------
    final = []
    used = []

    for s, e, lab in spans:
        t = text[s:e].strip()

        # remove tiny spans
        if e - s < 2:
            continue

        # remove overlapping spans
        overlap = False
        for (os_, oe_, _) in used:
            if not (e <= os_ or s >= oe_):    # overlapping
                overlap = True
                break
        if overlap:
            continue

        # entity-specific validation
        if lab == "CREDIT_CARD" and not valid_credit_card(t):
            continue

        if lab == "EMAIL" and not valid_email(t):
            continue

        if lab == "PHONE" and not valid_phone(t):
            continue

        if lab == "PERSON_NAME" and not valid_person_name(t):
            continue

        used.append((s, e, lab))
        final.append((s, e, lab))

    return final


# -------------------------------------------------------
# MAIN
# -------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="out")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", default="out/dev_pred.json")
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir if args.model_name is None else args.model_name,
        use_fast=True
    )
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    model.to(args.device)
    model.eval()

    results = {}

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            uid, text = obj["id"], obj["text"]

            enc = tokenizer(
                text,
                return_offsets_mapping=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )

            offsets = enc["offset_mapping"][0].tolist()
            input_ids = enc["input_ids"].to(args.device)
            attention_mask = enc["attention_mask"].to(args.device)

            with torch.no_grad():
                output = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = output.logits[0]
                probs = F.softmax(logits, dim=-1).max(dim=-1).values.cpu().tolist()
                pred_ids = logits.argmax(dim=-1).cpu().tolist()

            spans = decode_bio(text, offsets, pred_ids, probs)

            ents = [
                {
                    "start": int(s),
                    "end": int(e),
                    "label": lab,
                    "pii": bool(label_is_pii(lab))
                }
                for s, e, lab in spans
            ]
            results[uid] = ents

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()
