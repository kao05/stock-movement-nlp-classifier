import hashlib, json, random
from collections import Counter
import torch
from torch.utils.data import Dataset

K_MAIN = 5
MAX_LEN_LSTM = 64
MAX_LEN_BERT = 128
PAD, UNK = "<PAD>", "<UNK>"
SPLITS = {
    "train": ("2014-01-01", "2015-08-01"),
    "val":   ("2015-08-01", "2015-10-01"),
    "test":  ("2015-10-01", "2016-01-01"),
}

def load_groups(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def assign_split(target_date):
    for name, (a, b) in SPLITS.items():
        if a <= target_date < b:          # fechas YYYY-MM-DD comparan bien como texto
            return name
    return "fuera"

def select_indices(n_cand, group_id, split, epoch=0, k=K_MAIN):
    """Misma función para LSTM y BERTweet -> mismos tweets siempre.
    val/test: los k más recientes (tweets[:k]). train: muestreo con semilla (época, group_id)."""
    if n_cand <= k:
        return list(range(n_cand))
    if split != "train":
        return list(range(k))
    seed = int(hashlib.sha256(f"{epoch}|{group_id}".encode()).hexdigest()[:8], 16)
    return sorted(random.Random(seed).sample(range(n_cand), k))

def build_vocab(train_groups, min_freq=2):
    cnt = Counter()
    for g in train_groups:
        for t in g["tweets"]:
            cnt.update(t["tokens"])
    words = [w for w, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0])) if c >= min_freq]
    itos = [PAD, UNK] + words
    return {w: i for i, w in enumerate(itos)}, cnt

def encode_lstm(tokens, stoi, max_len=MAX_LEN_LSTM):
    return [stoi.get(t, 1) for t in tokens[:max_len]]   # 1 = <UNK>

def bert_text(tweet, field="raw_text"):
    if field == "raw_text":
        return tweet["raw_text"]
    # si se usa el texto preprocesado, se mapean los marcadores al formato de BERTweet
    return tweet["text"].replace("AT_USER", "@USER").replace("URL", "HTTPURL")

def encode_bert(tokenizer, texts, max_len=MAX_LEN_BERT, chunk=2000):
    out = []
    for i in range(0, len(texts), chunk):
        out += tokenizer(texts[i:i + chunk], truncation=True, max_length=max_len)["input_ids"]
    return out

class GroupDataset(Dataset):
    """meta: lista de dicts {group_id,label,n_cand}; encoded[i][j] = ids del tweet j (candidato) del grupo i."""
    def __init__(self, meta, encoded, split, k=K_MAIN):
        self.meta, self.encoded, self.split, self.k, self.epoch = meta, encoded, split, k, 0
    def set_epoch(self, epoch):
        self.epoch = epoch
    def __len__(self):
        return len(self.meta)
    def __getitem__(self, i):
        m = self.meta[i]
        idx = select_indices(m["n_cand"], m["group_id"], self.split, self.epoch, self.k)
        return {"group_id": m["group_id"], "label": m["label"], "idx": idx,
                "seqs": [self.encoded[i][j] for j in idx]}

def make_collate(pad_id):
    def collate(batch):
        B = len(batch)
        K = max(len(b["seqs"]) for b in batch)
        L = max(len(s) for b in batch for s in b["seqs"])
        ids = torch.full((B, K, L), pad_id, dtype=torch.long)
        token_mask = torch.zeros((B, K, L), dtype=torch.bool)
        tweet_mask = torch.zeros((B, K), dtype=torch.bool)
        for i, b in enumerate(batch):
            for j, s in enumerate(b["seqs"]):
                ids[i, j, :len(s)] = torch.tensor(s)
                token_mask[i, j, :len(s)] = True
                tweet_mask[i, j] = True
        return {"input_ids": ids, "token_mask": token_mask, "tweet_mask": tweet_mask,
                "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
                "group_ids": [b["group_id"] for b in batch]}
    return collate