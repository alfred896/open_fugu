"""Dataset di training: coppie (prompt q_i, distribuzione target p_i)."""
import torch
from torch.utils.data import Dataset


class RouterDataset(Dataset):
    def __init__(self, tasks, scores, tokenizer, max_len):
        by_id = {s.task_id: s for s in scores}
        self.items = [(t.prompt, by_id[t.id].soft_target)
                      for t in tasks if t.id in by_id]
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        prompt, target = self.items[i]
        enc = self.tok(prompt, truncation=True, max_length=self.max_len)
        return (torch.tensor(enc["input_ids"]),
                torch.tensor(enc["attention_mask"]),
                torch.tensor(target, dtype=torch.float32))


def make_collate(pad_id):
    def collate(batch):
        ids, masks, targets = zip(*batch)
        T = max(x.size(0) for x in ids)
        # right-padding: l'indice dell'ultimo token reale = attention_mask.sum(1)-1
        def pad(x, val):
            return torch.cat([x, x.new_full((T - x.size(0),), val)])
        input_ids = torch.stack([pad(x, pad_id) for x in ids])
        attn = torch.stack([pad(x, 0) for x in masks])
        tgt = torch.stack(targets)
        return input_ids, attn, tgt
    return collate
