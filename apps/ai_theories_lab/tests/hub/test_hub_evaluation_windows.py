"""本物のコーパスで作った評価窓が、015 の評価窓と同じであること(hub の印)。"""

from __future__ import annotations

from lab.core.artifacts import TOKENIZER_REPO_ID
from lab.core.evaluation import load_evaluation_windows, select_windows
from src.data.tokenizer import load_bpe_id_tokenizer_from_hub

# 015 のセル出力(6 章「データ」): 評価窓 147 個・12 本の記事、EVAL_WINDOWS_HASH(sha256 の先頭 16 桁)
EXPECTED_NUM_WINDOWS = 147
EXPECTED_NUM_ARTICLES = 12
EXPECTED_HASH = "fda0bc5f5ca5b332"
EXPECTED_WINDOWS_PER_ARTICLE = {
    338: 6, 339: 7, 340: 18, 341: 5, 342: 16, 343: 11,
    346: 2, 347: 8, 349: 11, 351: 16, 353: 4, 355: 43,
}  # fmt: skip
TRAINING_LENGTH = 256


def test_the_windows_are_the_same_as_in_015() -> None:
    tokenizer, _ = load_bpe_id_tokenizer_from_hub(TOKENIZER_REPO_ID)
    evaluation = load_evaluation_windows(tokenizer, TRAINING_LENGTH)
    assert evaluation.num_windows == EXPECTED_NUM_WINDOWS
    assert evaluation.num_articles == EXPECTED_NUM_ARTICLES
    assert {a: evaluation.articles.count(a) for a in set(evaluation.articles)} == (
        EXPECTED_WINDOWS_PER_ARTICLE
    )
    assert evaluation.window_hash() == EXPECTED_HASH
    assert select_windows(evaluation.articles, None) == list(range(EXPECTED_NUM_WINDOWS))
