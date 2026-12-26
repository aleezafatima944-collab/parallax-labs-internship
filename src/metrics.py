"""Character, word, and token length metrics for cleaned documents."""

from __future__ import annotations

from typing import TYPE_CHECKING

from transformers import AutoTokenizer

if TYPE_CHECKING:
    import pandas as pd
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_tokenizer(model_name: str = MODEL_NAME) -> PreTrainedTokenizerBase:
    """Load the tokenizer used by the embedding model.

    Args:
        model_name: Hugging Face tokenizer identifier to load.

    Returns:
        A tokenizer configured with a high ``model_max_length`` to avoid warnings.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.model_max_length = 10**9  # we only count tokens, so silence length warnings
    return tokenizer


def count_tokens(
    texts: list[str],
    tokenizer: PreTrainedTokenizerBase,
    batch_size: int = 256,
) -> list[int]:
    """Return the number of tokens in each text.

    Args:
        texts: List of text strings to tokenize.
        tokenizer: Loaded Hugging Face tokenizer instance.
        batch_size: Number of texts tokenized per batch.

    Returns:
        List of token counts corresponding to ``texts``.
    """
    counts: list[int] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = tokenizer(batch, add_special_tokens=False)["input_ids"]
        counts.extend(len(ids) for ids in encoded)
    return counts


def add_length_metrics(
    df: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase | None = None,
) -> pd.DataFrame:
    """Return a copy of the DataFrame with char_count, word_count and token_count.

    Args:
        df: Input DataFrame containing a ``text`` column.
        tokenizer: Optional pre-loaded tokenizer. Loads default model if ``None``.

    Returns:
        A copy of ``df`` with ``char_count``, ``word_count``, and ``token_count`` added.
    """
    result = df.copy()
    result["char_count"] = result["text"].str.len()
    result["word_count"] = result["text"].str.split().str.len()
    active_tokenizer = tokenizer or get_tokenizer()
    result["token_count"] = count_tokens(result["text"].tolist(), active_tokenizer)
    return result
