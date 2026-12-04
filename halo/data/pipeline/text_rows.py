"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.piece_cache import build_piece_cache_encoder
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        add_eos = append_eos and eos_id is not None
        # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
        if truncate:
            cap = max_length - 1 if add_eos else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row


def _encode_batch(tokenizer: PreTrainedTokenizer, texts: list[str]) -> list[list[int]]:
    """The ids alone: the mask and type ids the call would also build per row are rebuilt from the offsets. An HF
    tokenizer refuses an empty list, which a batch of rejected rows leaves."""
    if not texts:
        return []
    return tokenizer(
        texts, add_special_tokens=False, truncation=False, return_attention_mask=False, return_token_type_ids=False
    )["input_ids"]


def _encode_each(tokenizer, texts: list[str]) -> list[list[int]]:
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[pa.Table], pa.Table]:
    """The batched, Arrow-in and Arrow-out twin of :func:`build_text_row_processor`: the same ``input_ids`` and
    ``attention_mask`` per row, the rejection row for empty text included, from one tokenizer call per batch. The ids
    go to Arrow in one conversion and the mask is built from the row offsets, so no per-row Python list is made or
    re-read. Map it over an Arrow-formatted dataset with ``batched=True``."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    rejected_ids = build_rejection_row()["input_ids"]
    # Where the cut is proven exact for this tokenizer, each distinct word is encoded once per worker, and the
    # workers receive the Rust tokenizer alone. type(), not isinstance(): a backend proxy spoofs __class__, and only
    # an HF tokenizer is known to take a list.
    encode = build_piece_cache_encoder(tokenizer)
    encode_int32 = getattr(encode, "int32", None)
    if encode is None:
        encode = functools.partial(
            _encode_batch if issubclass(type(tokenizer), PreTrainedTokenizerBase) else _encode_each, tokenizer
        )
    if encode_int32 is not None and add_eos and not 0 <= eos_id < 2**31:
        encode_int32 = None  # an EOS id past int32 takes the list path, which widens the column
    rejected_int32 = np.asarray(rejected_ids, dtype=np.int32).tobytes()
    eos_int32 = np.asarray([eos_id], dtype=np.int32).tobytes() if add_eos and encode_int32 is not None else b""

    def int32_ids(texts: list, kept: list[int]) -> pa.ListArray:
        """The ids column from the encoder's int32 bytes: one join, no Python int per token."""
        rows = [rejected_int32] * len(texts)
        for index, ids in zip(kept, encode_int32([texts[index] for index in kept])):
            if cap is not None and len(ids) > 4 * cap:
                ids = ids[: 4 * cap]
            rows[index] = ids + eos_int32
        offsets = np.zeros(len(rows) + 1, dtype=np.int32)
        np.cumsum(np.fromiter(map(len, rows), dtype=np.int64, count=len(rows)) // 4, out=offsets[1:])
        values = pa.Array.from_buffers(pa.int32(), int(offsets[-1]), [None, pa.py_buffer(b"".join(rows))])
        return pa.ListArray.from_arrays(pa.array(offsets), values)

    def list_ids(texts: list, kept: list[int]) -> pa.ListArray:
        rows = [rejected_ids] * len(texts)
        for index, ids in zip(kept, encode([texts[index] for index in kept])):
            if cap is not None and len(ids) > cap:
                ids = ids[:cap]
            rows[index] = list(ids) + [eos_id] if add_eos else list(ids)
        # The widths datasets gives these two columns when a row map returns Python lists: int32 ids (int64 past it)
        # and an int8 mask.
        try:
            return pa.array(rows, type=pa.list_(pa.int32()))
        except (pa.ArrowInvalid, OverflowError):
            return pa.array(rows, type=pa.list_(pa.int64()))

    build_ids = int32_ids if encode_int32 is not None else list_ids

    def process_batch(batch: pa.Table) -> pa.Table:
        texts = batch.column(text_field).to_pylist()
        kept = [index for index, text in enumerate(texts) if isinstance(text, str) and text]
        input_ids = build_ids(texts, kept)
        offsets = input_ids.offsets
        mask = np.ones(len(input_ids.values), dtype=np.int8)
        if len(kept) < len(texts):
            starts = offsets.to_numpy()
            for index in set(range(len(texts))) - set(kept):
                mask[starts[index] : starts[index + 1]] = 0
        return pa.table({"input_ids": input_ids, "attention_mask": pa.ListArray.from_arrays(offsets, pa.array(mask))})

    return process_batch
