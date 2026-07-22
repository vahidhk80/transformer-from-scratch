from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
import torch
from collections import Counter
import re
from torch.utils.data.distributed import DistributedSampler
from src.distributed import DistributedContext

def simple_tokenizer(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()

def build_vocab(texts, max_vocab_size=20000, min_freq=2):

    counter = Counter()

    for text in texts:
        tokens = simple_tokenizer(text)
        counter.update(tokens)

    vocab = {
        "<pad>": 0,
        "<unk>": 1
    }

    for word, freq in counter.most_common():

        if freq < min_freq:
            continue

        if len(vocab) >= max_vocab_size:
            break

        vocab[word] = len(vocab)

    return vocab

def encode_text(text, vocab, max_len):
    tokens = simple_tokenizer(text)
    ids = [vocab.get(token, vocab["<unk>"]) for token in tokens]

    ids = ids[:max_len]

    padding_length = max_len - len(ids)
    ids += [vocab["<pad>"]] * padding_length
    
    return ids


class AGNewsDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        input_ids = encode_text(self.texts[index], self.vocab, self.max_len)
        label = self.labels[index]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "label": torch.tensor(label, dtype=torch.long),
        }


def get_dataloaders(
        batch_size: int, 
        max_len: int, 
        max_vocab_size: int,
        context: DistributedContext,
) -> tuple[
    DataLoader,
    DataLoader,
    dict[str, int],
    DistributedSampler | None,
]:
    dataset = load_dataset("ag_news")

    train_texts = dataset["train"]["text"]
    train_labels = dataset["train"]["label"]

    test_texts = dataset["test"]["text"]
    test_labels = dataset["test"]["label"]

    vocab = build_vocab(train_texts, max_vocab_size=max_vocab_size)

    train_dataset = AGNewsDataset(train_texts, train_labels, vocab, max_len)
    train_sampler = None

    if context.is_distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=context.world_size,
            rank=context.rank,
            shuffle=True,
            drop_last=False,
        )
    test_dataset = AGNewsDataset(test_texts, test_labels, vocab, max_len)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader, vocab, train_sampler