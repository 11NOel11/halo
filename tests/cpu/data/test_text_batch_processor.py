#!/usr/bin/env python
"""The batched raw-text map and the vectorized rejected-row filter keep every row the per-row path gives: the same
``input_ids`` and ``attention_mask`` per row, rejection rows for empty text, and the same rows dropped."""

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.piece_cache import build_piece_cache_encoder, piece_pattern
from halo.data.pipeline.rejected_rows import is_token_list_column, is_valid_example, valid_token_rows
from halo.data.pipeline.text_rows import build_text_batch_processor, build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "  Leading spaces, trailing spaces   ",
    "Line one\n\nLine two\n with a space",
    "Ünïcödé text: 中文字符 and an emoji 😀 too",
    "x>  </y> z <eos> literal special",
    "numbers 1,234.56 and symbols $%^&*()",
    "a " * 300,
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


@pytest.fixture(scope="module")
def hf_tokenizer() -> PreTrainedTokenizerFast:
    """A real fast tokenizer shaped like Gemma's: spaces normalized to a metaspace, BPE with byte fallback."""
    backend = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True))
    backend.normalizer = normalizers.Replace(" ", "▁")
    # Trained on words, as SentencePiece trains, so no token joins a newline to a letter or a letter to a "▁" (but
    # "▁" runs); then the converted pre-tokenizer, which splits nothing once spaces are "▁".
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split("\n", "isolated"), pre_tokenizers.Split("▁", "merged_with_next")]
    )
    bytes_ = [f"<0x{value:02X}>" for value in range(256)]
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=["<pad>", "<eos>", "<unk>", *bytes_])
    backend.train_from_iterator(_CORPUS * 20, trainer)
    backend.pre_tokenizer = pre_tokenizers.Split(" ", "merged_with_previous")
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def test_a_batch_of_only_rejected_rows(hf_tokenizer):
    """Every row of a batch empty or null: no tokenizer call on an empty list, only rejection rows."""
    texts = ["", None, ""]
    for tokenizer in (hf_tokenizer, _NotCached(hf_tokenizer)):
        assert _batch_map(tokenizer, texts, max_length=16) == _row_map(tokenizer, texts, max_length=16)


class _NotCached:
    """An HF tokenizer seen through a class the piece cache does not take, so the plain batch call runs."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.eos_token_id = tokenizer.eos_token_id

    def __call__(self, text, **kwargs):
        return self._tokenizer(text, **kwargs)


def _texts() -> list:
    """Real text, empty text and a null between them, in more rows than one batch."""
    return [_CORPUS[index % len(_CORPUS)] if index % 11 else ("" if index % 2 else None) for index in range(2500)]


def _row_map(tokenizer, texts, **kwargs) -> list[dict]:
    process = build_text_row_processor(tokenizer, **kwargs)
    return [process({"text": text}) for text in texts]


def _batch_map(tokenizer, texts, batch_size=1000, **kwargs) -> list[dict]:
    process = build_text_batch_processor(tokenizer, **kwargs)
    table = pa.table({"text": pa.array(texts, type=pa.string())})
    rows = []
    for start in range(0, len(texts), batch_size):
        rows += process(table.slice(start, batch_size)).to_pylist()
    return rows


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_length": 4096, "truncate": False},
        {"max_length": 16, "truncate": True},
        {"max_length": 16, "truncate": True, "append_eos": False},
        {"max_length": 1, "truncate": True},
    ],
)
def test_batch_processor_gives_the_row_processor_rows(hf_tokenizer, kwargs):
    texts = _texts()
    assert _batch_map(hf_tokenizer, texts, **kwargs) == _row_map(hf_tokenizer, texts, **kwargs)


def test_batch_processor_calls_a_non_hf_tokenizer_per_text():
    """A tokenizer that takes one string at a time (a backend proxy, a test fake) still gets one string per call."""

    class _OneString:
        eos_token_id = 7

        def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
            assert isinstance(text, str)
            return {"input_ids": [2 + len(word) for word in text.split()]}

    texts = _texts()
    tokenizer = _OneString()
    assert _batch_map(tokenizer, texts, max_length=8) == _row_map(tokenizer, texts, max_length=8)


def test_valid_token_rows_matches_is_valid_example():
    rows = [
        {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
        {"input_ids": [0], "attention_mask": [0]},
        {"input_ids": [], "attention_mask": []},
        {"input_ids": None, "attention_mask": None},
        {"input_ids": [5], "attention_mask": None},
        {"input_ids": [5, 6], "attention_mask": [0, 1]},
        {"input_ids": [5, 6], "attention_mask": [0, 0]},
    ]
    table = pa.Table.from_pylist(rows, schema=pa.schema({"input_ids": pa.list_(pa.int64()), "attention_mask": pa.list_(pa.int64())}))
    assert valid_token_rows(table) == [is_valid_example(row) for row in rows]
    # Sliced, as a worker's batch is, and without a mask column.
    assert valid_token_rows(table.slice(2, 4)) == [is_valid_example(row) for row in rows[2:6]]
    no_mask = table.drop_columns(["attention_mask"])
    assert valid_token_rows(no_mask) == [is_valid_example({"input_ids": row["input_ids"]}) for row in rows]


def test_batch_processor_widens_ids_past_int32():
    class _BigIds:
        eos_token_id = 2**40

        def __call__(self, text, add_special_tokens=True, truncation=False, **kwargs):
            return {"input_ids": [2**33 for _ in text.split()]}

    table = build_text_batch_processor(_BigIds(), max_length=8)(pa.table({"text": ["two words"]}))
    assert table.column("input_ids").type == pa.list_(pa.int64())
    assert table.to_pylist() == [{"input_ids": [2**33, 2**33, 2**40], "attention_mask": [1, 1, 1]}]


def test_is_token_list_column():
    dataset = Dataset.from_dict({"input_ids": [[1, 2]], "text": ["a"]})
    assert is_token_list_column(dataset, "input_ids")
    assert not is_token_list_column(dataset, "text")
    assert not is_token_list_column(dataset, "missing")


@pytest.mark.parametrize("num_proc", [1, 3])
@pytest.mark.parametrize("pack_sequences", [True, False])
def test_tokenize_dataset_text_mode_keeps_the_per_row_rows(hf_tokenizer, num_proc, pack_sequences):
    """End to end through tokenize_dataset, map workers included: the rows the per-row map and filter kept, in order,
    with the per-row path's column types."""
    texts = _texts()
    dataset = Dataset.from_dict({"text": texts, "id": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=16, num_proc=num_proc, pack_sequences=pack_sequences
    )

    tokenized = tokenize_dataset(dataset, hf_tokenizer, config)

    expected = [
        row
        for row in _row_map(hf_tokenizer, texts, max_length=16, truncate=not pack_sequences)
        if is_valid_example(row)
    ]
    stock = Dataset.from_dict({"text": texts}).map(
        build_text_row_processor(hf_tokenizer, max_length=16, truncate=not pack_sequences), remove_columns=["text"]
    )
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    assert tokenized.to_list() == expected
    assert tokenized.features == stock.features


def test_piece_cache_encoder_gives_the_tokenizer_ids(hf_tokenizer):
    """The Gemma-shaped tokenizer qualifies, and the cached pieces join to its ids on every text, twice (cold, warm)."""
    assert piece_pattern(hf_tokenizer) is not None
    encode = build_piece_cache_encoder(hf_tokenizer)
    texts = [text for text in _texts() if text] + ["a  b", " x", "x>  </y>", "\n\n a\n", "▁lit▁eral ▁▁"]
    expected = hf_tokenizer(texts, add_special_tokens=False)["input_ids"]
    assert encode(texts) == expected
    assert encode(texts) == expected


def test_piece_cache_refuses_a_tokenizer_it_cannot_cut(hf_tokenizer):
    """A pre-tokenizer that splits, or a vocabulary token joining a newline to a letter, leaves the stock path."""
    splitting = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(hf_tokenizer.backend_tokenizer.to_str()))
    splitting.backend_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    assert piece_pattern(splitting) is None

    joining = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(hf_tokenizer.backend_tokenizer.to_str()))
    joining.backend_tokenizer.model = models.BPE(
        vocab={**joining.backend_tokenizer.get_vocab(with_added_tokens=False), "a\nb": 10_000}, merges=[],
        unk_token="<unk>", byte_fallback=True,
    )
    assert piece_pattern(joining) is None

    class _NotHF:
        eos_token_id = 1

    assert piece_pattern(_NotHF()) is None


def test_piece_cache_survives_pickling_and_ignores_backend_truncation(hf_tokenizer, monkeypatch):
    """A worker that did not fork from the builder rebuilds the Rust tokenizer from the pickle, a forked one takes the
    parent's; truncation left on the backend by an earlier call is not applied, as the HF call with truncation=False
    does not apply it."""
    from multiprocess.reduction import ForkingPickler

    from halo.data.pipeline import piece_cache

    texts = [text for text in _texts() if text]
    expected = hf_tokenizer(texts, add_special_tokens=False)["input_ids"]
    encode = build_piece_cache_encoder(hf_tokenizer)
    hf_tokenizer.backend_tokenizer.enable_truncation(max_length=3)
    try:
        assert encode(texts) == expected
    finally:
        hf_tokenizer.backend_tokenizer.no_truncation()
    payload = bytes(ForkingPickler.dumps(encode))
    assert ForkingPickler.loads(payload)(texts) == expected  # the parent's tokenizer, by key
    monkeypatch.setattr(piece_cache, "_SHARED", type(piece_cache._SHARED)())
    assert ForkingPickler.loads(payload)(texts) == expected  # rebuilt from the JSON


def test_a_split_with_nothing_to_drop_skips_the_filter(hf_tokenizer, monkeypatch):
    """No rejected row: the in-process scan decides it and no filter (nor its workers) runs; the rows are unchanged."""
    import halo.data.preprocessed.tokenization as tokenization

    def refuse(*args, **kwargs):
        raise AssertionError("the filter ran on a split with nothing to drop")

    monkeypatch.setattr(tokenization, "coordinated_filter", refuse)
    texts = [text for text in _texts() if text]
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=16, num_proc=2)
    tokenized = tokenize_dataset(Dataset.from_dict({"text": texts}), hf_tokenizer, config)
    assert tokenized.to_list() == _row_map(hf_tokenizer, texts, max_length=16)
