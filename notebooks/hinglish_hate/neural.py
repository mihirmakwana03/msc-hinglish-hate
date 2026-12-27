"""One interface for the neural models: fine-tuned encoders and LoRA-tuned LLMs.

Every model in the project answers the same question (how likely is this post to be
hate?), so they share one class with a scikit-learn style interface:

    model = NeuralClassifier.llm("meta-llama/Llama-3.2-3B")
    model.fit(train_texts, train_labels, lr=1e-4, epochs=3)
    model.predict_proba(test_texts)     # one row per post: P(not hate), P(hate)
    model.save("models/llama_lora")

The training loop follows notebooks 13 and 14: weighted cross-entropy, AdamW,
10 percent warm-up then linear decay, and gradient clipping at 1.0.

How LoRA works here
-------------------
A 3-billion-parameter model is too large to retrain fully on 3,659 posts. LoRA
(Hu et al., 2021) freezes it and adds two thin matrices beside each attention layer.
Only those matrices and the final two-class layer are trained, which is well under
one percent of the weights.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

MAX_LEN = 128  # tokens per post, the same limit for every model

# The attention layers LoRA attaches to. Each model family names them differently.
LORA_LAYERS = {
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "phi3": ["qkv_proj", "o_proj"],
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds the GPU as well


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_llm_base(model_id: str):
    """Load a language model with a new two-class layer, in 16-bit to save memory."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Llama has no padding token
    tokenizer.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=2, dtype=torch.bfloat16)
    model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


class NeuralClassifier:
    """A Hugging Face classifier with `fit`, `predict_proba`, `save` and `load`."""

    def __init__(self, model, tokenizer, device: str | None = None,
                 half_precision: bool = False):
        self.device = device or default_device()
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.half_precision = half_precision

    # ------------------------------------------------------------- building
    @classmethod
    def encoder(cls, model_id: str, seed: int = 42, device: str | None = None):
        """A BERT-style encoder such as XLM-RoBERTa. All of its weights are trained."""
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        set_seed(seed)  # the new classification layer starts from random weights
        model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2)
        return cls(model, tokenizer, device)

    @classmethod
    def llm(cls, model_id: str, seed: int = 42, device: str | None = None,
            rank: int = 16, alpha: int = 32, dropout: float = 0.05):
        """A language model with LoRA. Only the adapters and the last layer are trained."""
        from peft import LoraConfig, TaskType, get_peft_model

        set_seed(seed)
        model, tokenizer = _load_llm_base(model_id)
        config = LoraConfig(task_type=TaskType.SEQ_CLS, r=rank, lora_alpha=alpha,
                            lora_dropout=dropout,
                            target_modules=LORA_LAYERS[model.config.model_type])
        model = get_peft_model(model, config)
        # The frozen weights stay in 16-bit. The trained ones need full precision,
        # otherwise small updates are rounded away.
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        return cls(model, tokenizer, device, half_precision=True)

    def parameter_counts(self) -> tuple[int, int]:
        """(trained, total) number of weights."""
        sizes = [(p.numel(), p.requires_grad) for p in self.model.parameters()]
        return sum(n for n, trained in sizes if trained), sum(n for n, _ in sizes)

    # ------------------------------------------------------------- training
    def fit(self, texts, labels, lr: float, epochs: int, batch_size: int = 16,
            stop_after: int | None = None, pad_to_max: bool = False,
            after_epoch=None, verbose: bool = True) -> list[float]:
        """Train the model and return the mean loss of each epoch.

        stop_after  : stop early while keeping the learning-rate schedule planned for
                      `epochs`, so a shorter run repeats the start of a longer one.
        pad_to_max  : pad every batch to MAX_LEN, as notebooks 13 and 14 did. Slower.
        after_epoch : optional function called as after_epoch(epoch, mean_loss).
        """
        labels = np.asarray(labels, dtype=int)
        class_weights = len(labels) / (2.0 * np.bincount(labels, minlength=2))
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float, device=self.device))

        batches = DataLoader(list(zip([str(t) for t in texts], labels.tolist())),
                             batch_size=batch_size, shuffle=True)
        trained = [p for p in self.model.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(trained, lr=lr, weight_decay=0.01)
        planned_steps = len(batches) * epochs
        schedule = get_linear_schedule_with_warmup(
            optimiser, int(0.1 * planned_steps), planned_steps)

        run_epochs = stop_after or epochs
        started, step, losses = time.time(), 0, []
        for epoch in range(1, run_epochs + 1):
            self.model.train()
            total = 0.0
            for batch_texts, batch_labels in batches:
                loss = loss_fn(self._logits(batch_texts, pad_to_max),
                               batch_labels.to(self.device))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trained, 1.0)
                optimiser.step()
                schedule.step()
                optimiser.zero_grad()
                total += loss.item()
                step += 1
                if verbose and step == 20:
                    left = (time.time() - started) / 20 * (len(batches) * run_epochs - 20)
                    print(f"    about {left / 60:.1f} min of training left in this run")
            losses.append(total / len(batches))
            if verbose:
                print(f"    epoch {epoch}/{run_epochs}  loss {losses[-1]:.4f}")
            if after_epoch:
                after_epoch(epoch, losses[-1])
        return losses

    # ------------------------------------------------------------- scoring
    def _logits(self, texts, pad_to_max: bool = False) -> torch.Tensor:
        # A blank post becomes a full stop, so there is always at least one token.
        batch = self.tokenizer([str(t) if str(t).strip() else "." for t in texts],
                               truncation=True, max_length=MAX_LEN,
                               padding="max_length" if pad_to_max else True,
                               return_tensors="pt")
        with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16,
                            enabled=self.half_precision):
            output = self.model(input_ids=batch["input_ids"].to(self.device),
                                attention_mask=batch["attention_mask"].to(self.device))
        return output.logits.float()

    @torch.inference_mode()
    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        """P(not hate) and P(hate) for each text, one row per text."""
        self.model.eval()
        texts = list(texts)
        parts = [torch.softmax(self._logits(texts[i:i + batch_size]), dim=1).cpu().numpy()
                 for i in range(0, len(texts), batch_size)]
        return np.vstack(parts) if parts else np.zeros((0, 2))

    # ------------------------------------------------------------- saving
    def save(self, folder, scorecard: dict | None = None) -> None:
        """Save the model. For an LLM only the small LoRA adapter is written."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        (folder / "scorecard.json").write_text(json.dumps(scorecard or {}, indent=2),
                                               encoding="utf-8")

    @classmethod
    def load(cls, folder, device: str | None = None):
        """Load a model written by `save`. An LLM also needs its base model."""
        folder = Path(folder)
        adapter = folder / "adapter_config.json"
        if adapter.exists():
            from peft import PeftModel

            base_id = json.loads(adapter.read_text(encoding="utf-8"))["base_model_name_or_path"]
            base, tokenizer = _load_llm_base(base_id)
            return cls(PeftModel.from_pretrained(base, str(folder)), tokenizer, device,
                       half_precision=True)
        return cls(AutoModelForSequenceClassification.from_pretrained(folder),
                   AutoTokenizer.from_pretrained(folder), device)
