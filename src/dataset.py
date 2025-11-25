import json
from typing import List, Dict, Any
from torch.utils.data import Dataset


class PIIDataset(Dataset):
    def __init__(self, path: str, tokenizer, label_list: List[str], max_length: int = 256, is_train: bool = True):
        self.items = []
        self.tokenizer = tokenizer
        self.label_list = label_list
        self.label2id = {l: i for i, l in enumerate(label_list)}
        self.max_length = max_length
        self.is_train = is_train

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                obj = json.loads(line)
                text = obj["text"]
                entities = obj.get("entities", [])

                # -----------------------------------------
                # Build character-level tag list
                # -----------------------------------------
                char_tags = ["O"] * len(text)

                for ent in entities:
                    s, e, lab = ent["start"], ent["end"], ent["label"]
                    if s < 0 or e > len(text) or s >= e:
                        continue

                    char_tags[s] = f"B-{lab}"
                    for i in range(s + 1, e):
                        char_tags[i] = f"I-{lab}"

                # -----------------------------------------
                # Tokenization with offsets
                # -----------------------------------------
                enc = self.tokenizer(
                    text,
                    return_offsets_mapping=True,
                    truncation=True,
                    max_length=self.max_length,
                    add_special_tokens=True,
                )

                offsets = enc["offset_mapping"]    # list of (start, end)
                input_ids = enc["input_ids"]
                attention_mask = enc["attention_mask"]

                # -----------------------------------------
                # Token-level BIO tags using offset ranges
                # -----------------------------------------
                bio_tags = []

                for (start, end) in offsets:
                    # Special tokens have (0,0)
                    if start == 0 and end == 0:
                        bio_tags.append("O")
                        continue

                    # Extract char-level tags for the span
                    span_tags = char_tags[start:end]

                    if not span_tags:
                        bio_tags.append("O")
                        continue

                    # Determine BIO tag for the full token span
                    # Priority: if any "B-<label>" at the start → B
                    # Else if any "I-<label>" → I
                    if span_tags[0].startswith("B-"):
                        bio_tags.append(span_tags[0])
                    else:
                        # Check if inside entity
                        inside = [t for t in span_tags if t.startswith("I-")]
                        if inside:
                            # use first entity type encountered
                            ent_type = inside[0][2:]
                            bio_tags.append("I-" + ent_type)
                        else:
                            bio_tags.append("O")

                # -----------------------------------------
                # map labels to ids
                # -----------------------------------------
                if len(bio_tags) != len(input_ids):
                    # fallback
                    bio_tags = ["O"] * len(input_ids)

                label_ids = [self.label2id.get(t, self.label2id["O"]) for t in bio_tags]

                self.items.append({
                    "id": obj["id"],
                    "text": text,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": label_ids,
                    "offset_mapping": offsets,
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ----------------------------------------------------
# Collate function (unchanged)
# ----------------------------------------------------

def collate_batch(batch, pad_token_id: int, label_pad_id: int = -100):
    input_ids_list = [x["input_ids"] for x in batch]
    attention_list = [x["attention_mask"] for x in batch]
    labels_list = [x["labels"] for x in batch]

    max_len = max(len(ids) for ids in input_ids_list)

    def pad(seq, pad_value, max_len):
        return seq + [pad_value] * (max_len - len(seq))

    input_ids = [pad(ids, pad_token_id, max_len) for ids in input_ids_list]
    attention_mask = [pad(am, 0, max_len) for am in attention_list]
    labels = [pad(lab, label_pad_id, max_len) for lab in labels_list]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "ids": [x["id"] for x in batch],
        "texts": [x["text"] for x in batch],
        "offset_mapping": [x["offset_mapping"] for x in batch],
    }
