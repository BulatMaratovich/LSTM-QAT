"""Data loading and preprocessing utilities for the IMDB dataset."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .utils import ensure_dir

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


@dataclass
class Vocabulary:
    """Simple vocabulary wrapper to map tokens to integer ids."""

    stoi: Dict[str, int]
    itos: List[str]

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        max_size: int,
        lowercase: bool = True,
        min_freq: int = 1,
    ) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for text in texts:
            tokens = tokenize_text(text, lowercase=lowercase)
            counter.update(tokens)

        # Reserve slots for PAD and UNK.
        most_common = [
            token for token, freq in counter.most_common(max_size - 2) if freq >= min_freq
        ]
        itos = [PAD_TOKEN, UNK_TOKEN] + most_common
        stoi = {token: idx for idx, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.stoi.get(token, self.stoi[UNK_TOKEN]) for token in tokens]


def tokenize_text(text: str, lowercase: bool = True) -> List[str]:
    text = text.lower() if lowercase else text
    return text.strip().split()


class SimpleTokenizer:
    """Whitespace tokenizer with word-index vocabulary."""

    def __init__(
        self,
        vocabulary: Vocabulary,
        max_length: int,
        lowercase: bool = True,
    ) -> None:
        self.vocab = vocabulary
        self.max_length = max_length
        self.lowercase = lowercase

    def encode(self, text: str) -> Tuple[List[int], int]:
        tokens = tokenize_text(text, lowercase=self.lowercase)
        ids = self.vocab.encode(tokens[: self.max_length])
        length = len(ids)
        if length < self.max_length:
            ids += [self.vocab.stoi[PAD_TOKEN]] * (self.max_length - length)
        return ids, length

    def save(self, path: str | Path) -> None:
        ensure_dir(Path(path).parent)
        np.savez_compressed(
            Path(path),
            stoi=np.array([self.vocab.stoi], dtype=object),
            itos=np.array(self.vocab.itos, dtype=object),
            max_length=self.max_length,
            lowercase=int(self.lowercase),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SimpleTokenizer":
        data = np.load(Path(path), allow_pickle=True)
        stoi = data["stoi"].item()
        itos = data["itos"].tolist()
        vocab = Vocabulary(stoi=stoi, itos=itos)
        max_length = int(data["max_length"])
        lowercase = bool(int(data["lowercase"]))
        return cls(vocab, max_length=max_length, lowercase=lowercase)


class IMDBDataset(Dataset):
    """PyTorch dataset wrapping tokenized IMDB reviews."""

    def __init__(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        tokenizer: SimpleTokenizer,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        ids, length = self.tokenizer.encode(self.texts[index])
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "lengths": torch.tensor(length, dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.float32),
        }


def _read_dataset(dataset_path: Path, fmt: str) -> pd.DataFrame:
    if fmt.lower() == "csv":
        return pd.read_csv(dataset_path)
    if fmt.lower() in {"parquet", "pq"}:
        return pd.read_parquet(dataset_path)
    raise ValueError(f"Unsupported dataset format: {fmt}")


def _load_local_dataset(cfg: Dict[str, Any]) -> Tuple[List[str], List[int]]:
    dataset_path = Path(cfg["paths"]["dataset_path"]).expanduser()
    fmt = cfg["paths"].get("format", "csv")
    text_col = cfg["data"].get("text_column", "text")
    label_col = cfg["data"].get("label_column", "label")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Download the IMDB dataset locally or switch to HuggingFace loading."
        )

    frame = _read_dataset(dataset_path, fmt=fmt)
    if text_col not in frame.columns or label_col not in frame.columns:
        available = ", ".join(frame.columns)
        raise KeyError(
            f"Columns '{text_col}'/'{label_col}' not found in dataset. Available: {available}"
        )

    texts = frame[text_col].astype(str).tolist()
    labels = frame[label_col].astype(int).tolist()
    return texts, labels


def _load_huggingface_dataset(cfg: Dict[str, Any]) -> Tuple[List[str], List[int], List[str], List[int]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - runtime dependency
        raise ImportError(
            "Failed to import 'datasets'. Install it via `pip install datasets`."
        ) from exc

    hf_cfg = cfg["paths"].get("huggingface", {})
    dataset_name = hf_cfg.get("name", "imdb")
    config_name = hf_cfg.get("config_name")
    cache_dir = hf_cfg.get("cache_dir")
    split_train = hf_cfg.get("split_train", "train")
    split_test = hf_cfg.get("split_test", "test")

    dataset = load_dataset(dataset_name, config_name, cache_dir=cache_dir)
    if split_train not in dataset:
        raise KeyError(f"Train split '{split_train}' not available in dataset '{dataset_name}'.")

    text_col = cfg["data"].get("text_column", "text")
    label_col = cfg["data"].get("label_column", "label")

    train_split = dataset[split_train]
    train_texts = [str(x) for x in train_split[text_col]]
    train_labels = [int(x) for x in train_split[label_col]]

    if split_test and split_test in dataset:
        test_split = dataset[split_test]
        test_texts = [str(x) for x in test_split[text_col]]
        test_labels = [int(x) for x in test_split[label_col]]
    else:
        test_texts, test_labels = [], []

    return train_texts, train_labels, test_texts, test_labels


def load_splits(
    cfg: Dict[str, Any],
    seed: int,
    tokenizer: Optional[SimpleTokenizer] = None,
) -> Tuple[IMDBDataset, IMDBDataset, IMDBDataset, SimpleTokenizer]:
    """Load IMDB splits according to the provided config dictionary."""
    dataset_source = cfg["paths"].get("dataset_source", "local").lower()

    if dataset_source == "huggingface":
        train_texts_all, train_labels_all, hf_test_texts, hf_test_labels = _load_huggingface_dataset(cfg)
        pool_texts = train_texts_all
        pool_labels = train_labels_all
        fixed_test = (hf_test_texts, hf_test_labels)
    else:
        texts, labels = _load_local_dataset(cfg)
        pool_texts = texts
        pool_labels = labels
        fixed_test = None

    val_split = cfg["data"].get("val_split", 0.1)
    test_split = cfg["data"].get("test_split", 0.1)

    pool_texts_list = list(pool_texts)
    pool_labels_list = list(pool_labels)
    initial_count = len(pool_texts_list)

    if fixed_test and fixed_test[0]:
        if test_split not in (0, 0.0):
            warnings.warn(
                "Test split is provided by the dataset; 'data.test_split' is ignored.",
                RuntimeWarning,
            )
        X_test, y_test = fixed_test
    else:
        stratify = pool_labels_list if len(set(pool_labels_list)) > 1 else None
        if test_split > 0:
            try:
                pool_texts_list, X_test, pool_labels_list, y_test = train_test_split(
                    pool_texts_list,
                    pool_labels_list,
                    test_size=test_split,
                    random_state=seed,
                    stratify=stratify,
                )
            except ValueError:
                pool_texts_list, X_test, pool_labels_list, y_test = train_test_split(
                    pool_texts_list,
                    pool_labels_list,
                    test_size=test_split,
                    random_state=seed,
                    stratify=None,
                )
        else:
            X_test, y_test = [], []

    remaining_count = len(pool_texts_list)
    stratify_train = pool_labels_list if len(set(pool_labels_list)) > 1 else None
    if val_split > 0 and remaining_count > 1:
        val_size = int(round(val_split * initial_count))
        if val_size >= remaining_count:
            val_size = max(remaining_count - 1, 0)
        if val_size > 0:
            test_size = val_size
            stratify_arg = stratify_train if stratify_train is not None else None
            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    pool_texts_list,
                    pool_labels_list,
                    test_size=test_size,
                    random_state=seed,
                    stratify=stratify_arg,
                )
            except ValueError:
                X_train, X_val, y_train, y_val = train_test_split(
                    pool_texts_list,
                    pool_labels_list,
                    test_size=test_size,
                    random_state=seed,
                    stratify=None,
                )
        else:
            X_train, X_val, y_train, y_val = pool_texts_list, [], pool_labels_list, []
    else:
        X_train, X_val, y_train, y_val = pool_texts_list, [], pool_labels_list, []

    tokenizer_cfg = cfg["data"].get("tokenizer", {})
    vocab_size = tokenizer_cfg.get("vocab_size", 20000)
    max_length = tokenizer_cfg.get("max_length", 200)
    lowercase = tokenizer_cfg.get("lowercase", True)
    min_freq = tokenizer_cfg.get("min_freq", 1)

    if tokenizer is None:
        vocab = Vocabulary.build(
            texts=X_train,
            max_size=vocab_size,
            lowercase=lowercase,
            min_freq=min_freq,
        )
        tokenizer = SimpleTokenizer(vocab, max_length=max_length, lowercase=lowercase)


    train_set = IMDBDataset(X_train, y_train, tokenizer)
    val_set = IMDBDataset(X_val, y_val, tokenizer) if X_val else IMDBDataset([], [], tokenizer)
    test_set = IMDBDataset(X_test, y_test, tokenizer)
    return train_set, val_set, test_set, tokenizer


def collate_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    input_ids = torch.stack([item["input_ids"] for item in batch], dim=0)
    lengths = torch.stack([item["lengths"] for item in batch], dim=0)
    labels = torch.stack([item["labels"] for item in batch], dim=0)
    return {"input_ids": input_ids, "lengths": lengths, "labels": labels}


def create_dataloaders(
    cfg: Dict[str, Any],
    seed: int,
    tokenizer: Optional[SimpleTokenizer] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, SimpleTokenizer]:
    train_set, val_set, test_set, tokenizer = load_splits(cfg, seed=seed, tokenizer=tokenizer)
    batch_size = cfg["data"]["batch_size"]
    num_workers = cfg["data"].get("num_workers", 0)
    shuffle = cfg["data"].get("shuffle", True)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_batch,
    )
    return train_loader, val_loader, test_loader, tokenizer
