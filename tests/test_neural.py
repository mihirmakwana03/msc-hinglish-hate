"""LoRA training on a tiny made-up Llama, so nothing is downloaded and no GPU is needed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast  # noqa: E402

from hinglish_hate.neural import NeuralClassifier  # noqa: E402

HATE, FINE = ["bura bura log", "bura din", "log bura"], ["accha din", "accha log", "din accha hai"]
TEXTS, LABELS = (HATE + FINE) * 6, ([1] * 3 + [0] * 3) * 6


@pytest.fixture(scope="module")
def tiny_llama(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny_llama")
    words = ["<unk>", "</s>", "."] + sorted({w for t in TEXTS for w in t.split()})
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>",
                            eos_token="</s>").save_pretrained(folder)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                 bos_token_id=None, eos_token_id=1)).save_pretrained(folder)
    return str(folder)


def test_only_the_adapter_and_last_layer_are_trained(tiny_llama):
    model = NeuralClassifier.llm(tiny_llama, device="cpu")
    trained, total = model.parameter_counts()
    assert 0 < trained < total
    names = [n for n, p in model.model.named_parameters() if p.requires_grad]
    assert all("lora_" in n or "score" in n for n in names)

    frozen = {n: p.clone() for n, p in model.model.named_parameters() if not p.requires_grad}
    losses = model.fit(TEXTS, LABELS, lr=1e-2, epochs=4, batch_size=8, verbose=False)
    assert losses[-1] < losses[0]
    assert all(torch.equal(p, frozen[n]) for n, p in model.model.named_parameters() if n in frozen)


def test_saved_model_gives_the_same_answers_when_loaded(tiny_llama, tmp_path):
    model = NeuralClassifier.llm(tiny_llama, device="cpu")
    model.fit(TEXTS, LABELS, lr=1e-2, epochs=2, batch_size=8, verbose=False)
    model.save(tmp_path / "saved", {"name": "tiny"})
    again = NeuralClassifier.load(tmp_path / "saved", device="cpu")
    np.testing.assert_allclose(model.predict_proba(TEXTS), again.predict_proba(TEXTS), atol=1e-5)


def test_probabilities_are_valid_even_for_blank_posts(tiny_llama):
    p = NeuralClassifier.llm(tiny_llama, device="cpu").predict_proba(["", "   ", "bura log", "naya"])
    assert p.shape == (4, 2) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-5)


def test_stopping_early_repeats_the_start_of_the_longer_run(tiny_llama):
    long = NeuralClassifier.llm(tiny_llama, seed=1, device="cpu").fit(
        TEXTS, LABELS, lr=1e-2, epochs=3, batch_size=8, verbose=False)
    short = NeuralClassifier.llm(tiny_llama, seed=1, device="cpu").fit(
        TEXTS, LABELS, lr=1e-2, epochs=3, stop_after=2, batch_size=8, verbose=False)
    np.testing.assert_allclose(short, long[:2], rtol=1e-4)
