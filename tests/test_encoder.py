import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.embeddings.encoder import Encoder


def test_encoder_loads_and_batches_embeddings_on_cpu(monkeypatch):
    vectors = MagicMock()
    vectors.tolist.return_value = [[0.25, 0.75]]
    fake_model = MagicMock()
    fake_model.encode.return_value = vectors
    constructor = MagicMock(return_value=fake_model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))

    encoder = Encoder("test-model")
    result = encoder.encode(["first passage", "second passage"], batch_size=2)

    constructor.assert_called_once_with("test-model", device="cpu")
    fake_model.encode.assert_called_once_with(
        ["first passage", "second passage"],
        batch_size=2,
        device="cpu",
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    assert result == [[0.25, 0.75]]


def test_encoder_empty_input_does_not_load_model(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    encoder = Encoder("test-model")

    assert encoder.encode([]) == []
    constructor.assert_not_called()


def test_encoder_rejects_invalid_batch_size():
    encoder = Encoder("test-model")
    try:
        encoder.encode(["text"], batch_size=0)
    except ValueError as exc:
        assert "batch_size" in str(exc)
    else:
        raise AssertionError("invalid batch size should be rejected")
