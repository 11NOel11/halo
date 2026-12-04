"""Exact cached encoding for BPE tokenizers whose pre-tokenizer never splits a document.

A SentencePiece BPE converted to ``tokenizers`` (Gemma's, among others) normalizes every ``" "`` to ``"▁"`` and then
splits on ``" "``, which no longer occurs: the whole document reaches the BPE model as one word, so it is merged from
single characters every time and no word is ever reused. A BPE merge joins two adjacent symbols into a token of the
vocabulary, so it can only cross the boundary between characters ``a`` and ``b`` when some vocabulary token holds
``ab``. Where none does, the two sides merge independently, each in the order of its own ranks, and encoding them
apart gives the ids that encoding them together gives. :func:`build_piece_cache_encoder` cuts documents at such
boundaries only, before a word's leading space and at the edges of a newline run, encodes each distinct piece once
with the tokenizer itself and joins the cached ids.
"""

import json
import re
import uuid
import weakref
from collections.abc import Callable

import numpy as np
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase

_METASPACE = "▁"
# The Rust tokenizers of live encoders, by key: a forked map worker finds its parent's here, already built.
_SHARED: "weakref.WeakValueDictionary[str, _SharedTokenizer]" = weakref.WeakValueDictionary()


class _SharedTokenizer:
    """A Rust tokenizer that pickles as its JSON and a key. A forked worker, which inherits the parent's memory, takes
    the parent's tokenizer by the key and skips rebuilding it from the JSON (seconds per worker for a large
    vocabulary); any other process rebuilds it."""

    def __init__(self, backend: Tokenizer, key: str | None = None):
        self.backend = backend
        self.key = key or uuid.uuid4().hex
        _SHARED[self.key] = self

    def __reduce__(self):
        return _restore_shared, (self.key, self.backend.to_str())


def _restore_shared(key: str, serialized: str) -> "_SharedTokenizer":
    shared = _SHARED.get(key)
    return shared if shared is not None else _SharedTokenizer(Tokenizer.from_str(serialized), key)


def _component(component) -> dict | None:
    return None if component is None else json.loads(component.__getstate__())


def _splits_nothing(pre_tokenizer: dict | None) -> bool:
    """No pre-tokenizer, or a split on ``" "`` alone, which a space-to-``▁`` normalizer leaves nothing to find."""
    return pre_tokenizer is None or (
        pre_tokenizer.get("type") == "Split" and pre_tokenizer.get("pattern") == {"String": " "}
    )


def piece_pattern(tokenizer) -> re.Pattern | None:
    """The pieces regex for ``tokenizer``, or None where the cut is not proven exact for it: a fast tokenizer with a
    ``" "`` to ``"▁"`` normalizer, a pre-tokenizer that splits nothing, a plain BPE model, and added tokens matched
    anywhere that hold no space, ``▁`` or newline (so none spans a cut)."""
    if not issubclass(type(tokenizer), PreTrainedTokenizerBase) or not getattr(tokenizer, "is_fast", False):
        return None
    backend = tokenizer.backend_tokenizer
    model = backend.model
    if type(model).__name__ != "BPE" or model.dropout or model.continuing_subword_prefix or model.end_of_word_suffix:
        return None
    if getattr(model, "ignore_merges", False):  # a whole piece found in the vocabulary would skip its merges
        return None
    normalizer = _component(backend.normalizer)
    if normalizer != {"type": "Replace", "pattern": {"String": " "}, "content": _METASPACE}:
        return None
    if not _splits_nothing(_component(backend.pre_tokenizer)):
        return None
    for added in backend.get_added_tokens_decoder().values():
        if added.lstrip or added.rstrip or added.single_word or any(c in added.content for c in f" {_METASPACE}\n"):
            return None
    # The characters a "▁" may follow inside a token: no cut before a space or "▁" that follows one of them.
    joined = set()
    newline_joins = False
    for token in backend.get_vocab(with_added_tokens=False):
        if "\n" not in token and _METASPACE not in token[1:]:
            continue
        for index in range(1, len(token)):
            if token[index] == _METASPACE:
                joined.add(token[index - 1])
            if (token[index] == "\n") != (token[index - 1] == "\n"):
                newline_joins = True
    if "\n" in joined or newline_joins:
        return None
    if _METASPACE in joined:
        joined.add(" ")
    # A piece: a newline run, or a run of spaces and the word after it, carried on past a space that follows a
    # character in ``joined``. A space run after "▁"-joining characters stays whole either way; cutting less is exact.
    word = f"(?:[ {_METASPACE}]+[^ {_METASPACE}\\n]*|[^ {_METASPACE}\\n]+)"
    carried = "".join(sorted(joined - {" ", _METASPACE}))
    if carried:
        word += f"(?:(?<=[{re.escape(carried)}])[ {_METASPACE}]+[^ {_METASPACE}\\n]*)*"
    return re.compile(f"\\n+|{word}")


def build_piece_cache_encoder(tokenizer) -> Callable[[list[str]], list[list[int]]] | None:
    """A batch encoder giving ``tokenizer(texts, add_special_tokens=False)["input_ids"]``, or None where
    :func:`piece_pattern` does not apply. Its ``int32`` attribute gives each text's ids as native int32 bytes instead,
    joined from bytes cached per piece, for a caller that builds an Arrow column without a Python int per token. Each
    map worker fills its own cache. It holds the Rust tokenizer alone, not the HF one: that pickles as its JSON in well
    under a second, where pickling the HF tokenizer for the map workers took seconds."""
    pattern = piece_pattern(tokenizer)
    if pattern is None or tokenizer.backend_tokenizer.get_vocab_size(with_added_tokens=True) >= 2**31:
        return None
    find_pieces = pattern.findall
    shared = _SharedTokenizer(tokenizer.backend_tokenizer)
    cache: dict[str, bytes] = {}

    def encode_int32(texts: list[str]) -> list[bytes]:
        backend = shared.backend
        # What the HF call sets for truncation=False and no padding, which a later HF call may have changed.
        if backend.truncation is not None:
            backend.no_truncation()
        if backend.padding is not None:
            backend.no_padding()
        documents = [find_pieces(text) for text in texts]
        missing = list({piece: None for pieces in documents for piece in pieces if piece not in cache})
        if missing:
            # The Rust tokenizer itself, which the HF call runs for these arguments, without its per-text Python.
            encoded = backend.encode_batch_fast(missing, add_special_tokens=False)
            cache.update(zip(missing, (np.asarray(encoding.ids, dtype=np.int32).tobytes() for encoding in encoded)))
        lookup = cache.__getitem__
        rows = []
        for text, pieces in zip(texts, documents):
            if sum(map(len, pieces)) != len(text):  # a piece gap would drop text: never cut such a document
                rows.append(np.asarray(backend.encode(text, add_special_tokens=False).ids, dtype=np.int32).tobytes())
            else:
                rows.append(b"".join(map(lookup, pieces)))
        return rows

    def encode(texts: list[str]) -> list[list[int]]:
        return [np.frombuffer(row, dtype=np.int32).tolist() for row in encode_int32(texts)]

    encode.int32 = encode_int32
    return encode
