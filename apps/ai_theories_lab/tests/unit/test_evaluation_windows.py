"""評価窓(``lab/core/evaluation.py``)の試験(代替のコーパスを使う)。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from huggingface_hub import hf_hub_download

from lab.core.artifacts import Resources
from lab.core.evaluation import (
    CORPUS_REPO_ID,
    DEFAULT_NUM_WINDOWS,
    MAX_FACTOR,
    VALIDATION_RATIO,
    WINDOWS_PER_ARTICLE,
    bits_per_byte,
    chunk_target_bytes,
    select_windows,
    split_into_chunks,
)


def test_windows_have_the_length_eight_times_the_training_length(resources: Resources) -> None:
    evaluation = resources.evaluation
    length = resources.models["main"].max_sequence_length
    assert evaluation.sequence_length == length
    assert evaluation.window_length == MAX_FACTOR * length
    assert evaluation.windows.shape == (evaluation.num_windows, MAX_FACTOR * length)
    assert evaluation.windows.dtype == np.int64
    assert len(evaluation.articles) == evaluation.num_windows


def test_each_window_is_a_contiguous_part_of_one_article(resources: Resources) -> None:
    """どの窓も、1 つの記事の区間を符号化したトークン列の連続した部分列である(015 と同じ)。"""
    corpus = Path(hf_hub_download(CORPUS_REPO_ID, "corpus.txt", repo_type="dataset")).read_text(
        encoding="utf-8"
    )
    metadata = json.loads(
        Path(hf_hub_download(CORPUS_REPO_ID, "metadata.json", repo_type="dataset")).read_text(
            encoding="utf-8"
        )
    )
    validation_start = len(corpus) - int(len(corpus) * VALIDATION_RATIO)
    evaluation = resources.evaluation
    spans = {o["manifest_index"]: o for o in metadata["article_offsets"]}
    for article in sorted(set(evaluation.articles)):
        span = spans[article]
        ids = resources.tokenizer.encode(corpus[max(span["start"], validation_start) : span["end"]])
        rows = [i for i, a in enumerate(evaluation.articles) if a == article]
        for k, row in enumerate(rows):
            offset = k * evaluation.window_length
            assert (
                evaluation.windows[row].tolist() == ids[offset : offset + evaluation.window_length]
            )


def test_token_bytes_match_the_utf8_bytes_of_the_decoded_text(resources: Resources) -> None:
    evaluation = resources.evaluation
    window = evaluation.windows[0]
    decoded = resources.tokenizer.decode(window.tolist())
    assert int(evaluation.token_bytes[window].sum()) == len(decoded.encode("utf-8"))


def test_the_default_selection_is_deterministic_and_spans_articles(resources: Resources) -> None:
    articles = resources.evaluation.articles
    chosen = select_windows(articles, DEFAULT_NUM_WINDOWS)
    assert chosen == select_windows(list(articles), DEFAULT_NUM_WINDOWS)
    assert len(chosen) == DEFAULT_NUM_WINDOWS
    picked = [articles[i] for i in chosen]
    assert len(set(picked)) == DEFAULT_NUM_WINDOWS // WINDOWS_PER_ARTICLE
    assert all(picked.count(a) == WINDOWS_PER_ARTICLE for a in set(picked))
    assert resources.evaluation.choice_counts() == (
        DEFAULT_NUM_WINDOWS,
        resources.evaluation.num_windows,
    )


@pytest.mark.parametrize(
    ("articles", "max_windows", "expected"),
    [
        # 窓を 2 個以上持つ記事を先頭から選び、それぞれ先頭の 2 窓(1 窓だけの記事は飛ばす)
        ((7, 7, 7, 8, 9, 9), 4, [0, 1, 4, 5]),
        ((7, 7, 7, 8, 9, 9), None, [0, 1, 2, 3, 4, 5]),
        ((7, 7, 7, 8, 9, 9), 6, [0, 1, 2, 3, 4, 5]),
        ((7, 7, 7, 8, 9, 9), 2, [0, 1]),
    ],
)
def test_select_windows_follows_the_rule_of_015(
    articles: tuple[int, ...], max_windows: int | None, expected: list[int]
) -> None:
    assert select_windows(articles, max_windows) == expected


def test_chunks_and_bits_per_byte() -> None:
    windows = np.arange(2 * 8 * 4, dtype=np.int64).reshape(2, 32) % 5
    chunks = split_into_chunks(windows, 4)
    assert chunks.shape == (16, 4)
    assert np.array_equal(chunks.reshape(2, 32), windows)
    token_bytes = np.array([1, 2, 3, 1, 2], dtype=np.int64)
    target = chunk_target_bytes(chunks, token_bytes)
    assert target.shape == (16, 3)
    losses = np.full(target.shape, np.log(2.0))  # 1 トークンあたり 1 ビット
    assert bits_per_byte(losses, target) == pytest.approx(target.size / target.sum(), rel=1e-12)
    with pytest.raises(ValueError, match="形状"):
        bits_per_byte(losses[:, 1:], target)
