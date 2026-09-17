"""Uniform prediction wrappers for the intervention study.

Every model exposes the same interface:
    predict(text, aspect="overall") -> (label: str, proba: dict[str,float])
where proba has keys "positive","negative","neutral" summing to ~1.

This lets the metrics layer stay model-agnostic. New models (extended BERT,
RoBERTa, LLM) plug in by adding a wrapper with the same interface.
"""
from __future__ import annotations
import torch
from torch.utils.data import DataLoader
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

LABELS = ["positive", "negative", "neutral"]
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class BaselineModel:
    """Rule-based VADER baseline. Confidence proxy = normalized pos/neg/neu components.

    The label follows the project's baseline thresholding on compound so it stays
    consistent with src/models/baseline.py; the proba is VADER's component split.
    """
    name = "baseline"

    def __init__(self):
        self._v = SentimentIntensityAnalyzer()

    def predict(self, text: str, aspect: str = "overall"):
        s = self._v.polarity_scores(text)
        proba = {"positive": s["pos"], "negative": s["neg"], "neutral": s["neu"]}
        c = s["compound"]
        label = "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
        return label, proba


class _NeuralModel:
    """Shared logic for the three fine-tuned transformer wrappers."""
    def __init__(self, model, DatasetClass, use_token_types: bool, name: str):
        self._m = model.eval()
        self._DS = DatasetClass
        self._tti = use_token_types
        self.name = name

    def predict(self, text: str, aspect: str = "overall"):
        ds = self._DS([{"review": text, "aspect": aspect, "sentiment": "positive"}])
        batch = next(iter(DataLoader(ds, batch_size=1)))
        args = [batch["input_ids"].to(DEVICE), batch["attention_mask"].to(DEVICE)]
        if self._tti:
            args.append(batch["token_type_ids"].to(DEVICE))
        with torch.no_grad():
            logits = self._m(*args)
            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        proba = {LABELS[i]: probs[i] for i in range(3)}
        return max(proba, key=proba.get), proba


def load_bert(ckpt="checkpoints/bert_absa_best.pt"):
    from src.models.bert_absa import BertABSA
    from src.data.dataset import ABSADataset
    m = BertABSA().to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return _NeuralModel(m, ABSADataset, True, "bert")


def load_extended(ckpt="checkpoints/extended_bert_best.pt"):
    from src.models.extended_bert import ExtendedBertABSA
    from src.data.extended_dataset import ExtendedABSADataset
    m = ExtendedBertABSA().to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return _NeuralModel(m, ExtendedABSADataset, True, "extended")


def load_roberta(ckpt="checkpoints/roberta_absa_best.pt"):
    from src.models.robertaabsa import RobertaABSA
    from src.data.roberta_dataset import RobertaABSADataset
    m = RobertaABSA().to(DEVICE)
    m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    return _NeuralModel(m, RobertaABSADataset, False, "roberta")
