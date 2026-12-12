"""代替のアーティファクト(乱数の重み)。

構造だけが本物と同じで重みが乱数のモデル(``main``・``gqa``・``sft-synthetic``)と、小さな語彙の
トークナイザと、評価窓を作るコーパス(Dataset)を、Hugging Face のキャッシュと同じ配置
(``refs/``・``snapshots/``)で作る。
オフラインで読み込めば、アプリのコードは Hub から取得する経路(``hf_hub_download``)をそのまま通る。
重みが乱数なので、**生成される文章や応答の中身には意味がなく、モデルの性能は何も確かめられない。**
確かめるのは、コードの経路と、理論が要求する不変条件である。
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

import src.data.text as text_module
from lab.core.artifacts import MODEL_REPO_ID, TOKENIZER_REPO_ID, build_model
from lab.core.evaluation import CORPUS_REPO_ID, MANIFEST_NAME, VALIDATION_RATIO
from src.data.instruction import SEEN_INSTRUCTIONS, UNSEEN_INSTRUCTIONS, WORD_VOCABULARY
from src.data.tokenizer import BPEIDTokenizer, learn_bpe, save_bpe_id_tokenizer_json
from tests.constants import GQA_KEY_VALUE_HEADS, PRODUCTION_CONFIG

STAND_IN_VOCABULARY_SIZE = 700

# 注意の重みやトークン分割の試験が使う、いくつかの英文(語彙の学習にも使う)
TRAINING_SENTENCES = [
    "The history of the city began when the river town grew into a market and a port.",
    "Albert Einstein was born in a small town, and the film was released in the spring.",
    "The unbelievable results were unexpectedly interesting for the tokenization of words.",
]


def _write_repository(
    cache_dir: Path,
    repo_id: str,
    revisions: dict[str, dict[str, bytes]],
    repo_type: str = "model",
) -> None:
    """Hugging Face のキャッシュと同じ配置(refs/・snapshots/)でリポジトリを書く。"""
    repo_dir = cache_dir / f"{repo_type}s--{repo_id.replace('/', '--')}"
    for revision, files in revisions.items():
        commit = hashlib.sha1(f"{repo_id}@{revision}".encode()).hexdigest()
        snapshot = repo_dir / "snapshots" / commit
        snapshot.mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
        (repo_dir / "refs" / revision).write_text(commit, encoding="utf-8")
        for name, content in files.items():
            (snapshot / name).write_bytes(content)


def build_stand_in_artifacts(directory: Path) -> Path:
    """代替のアーティファクトを ``directory`` に作り、Hugging Face のキャッシュの
    ディレクトリを返す。
    """
    corpus = " ".join(
        [
            *TRAINING_SENTENCES,
            "### Instruction: ### Response: ### End Words:",
            *(
                t
                for table in (SEEN_INSTRUCTIONS, UNSEEN_INSTRUCTIONS)
                for ts in table.values()
                for t in ts
            ),
            *WORD_VOCABULARY,
            *WORD_VOCABULARY,
        ]
    )
    bpe = learn_bpe(corpus, STAND_IN_VOCABULARY_SIZE, byte_level=True, max_chunk_bytes=64)
    symbol_to_id = {symbol: i for i, symbol in enumerate(sorted(bpe.vocab))}
    tokenizer = BPEIDTokenizer(bpe, symbol_to_id)
    tokenizer_path = directory / "tokenizer.json"
    save_bpe_id_tokenizer_json(tokenizer, tokenizer_path)

    config = {**PRODUCTION_CONFIG, "vocabulary_size": tokenizer.vocab_size}
    revisions: dict[str, dict[str, bytes]] = {}
    for seed, (revision, key_value_heads) in enumerate(
        (("main", None), ("gqa", GQA_KEY_VALUE_HEADS), ("sft-synthetic", None))
    ):
        revision_config = dict(config)
        if key_value_heads is not None:
            revision_config["num_key_value_heads"] = key_value_heads
        torch.manual_seed(seed)
        model = build_model(revision_config)
        checkpoint_path = directory / f"{revision}.pt"
        torch.save(model.state_dict(), checkpoint_path)
        revisions[revision] = {
            "config.json": json.dumps(revision_config).encode("utf-8"),
            "model_state.pt": checkpoint_path.read_bytes(),
        }
    cache_dir = directory / "hub"
    _write_repository(cache_dir, MODEL_REPO_ID, revisions)
    _write_repository(
        cache_dir, TOKENIZER_REPO_ID, {"main": {"tokenizer.json": tokenizer_path.read_bytes()}}
    )
    _write_repository(
        cache_dir, CORPUS_REPO_ID, {"main": build_stand_in_corpus()}, repo_type="dataset"
    )
    return cache_dir


STAND_IN_LONG_ARTICLES = 12
"""検証の部分に入る長い記事の数(評価窓を 2 個以上持つ記事を、16 窓に要る 8 本より多くする)。"""
STAND_IN_LONG_ARTICLE_WORDS = 5000
STAND_IN_SHORT_ARTICLE_WORDS = 3000


def build_stand_in_corpus() -> dict[str, bytes]:
    """本物のコーパスと同じ形の ``corpus.txt`` と ``metadata.json``(中身は乱数の英単語の列)。

    記事の数とリビジョン ID は本物のマニフェスト(``en_006_pretraining.json``)と同じにし、
    ``article_offsets`` を付ける(``validate_wikipedia_article_offsets()`` の検証を通る形)。
    末尾の記事を長くし、検証の部分(末尾 5%)に、評価窓を 2 個以上持つ記事が 8 本以上入るようにする。
    """
    manifest_path = Path(text_module.__file__).parent / "wikipedia_manifests" / MANIFEST_NAME
    items = list(json.loads(manifest_path.read_text(encoding="utf-8")).items())
    rng = random.Random(0)
    words = [w.lower() for w in WORD_VOCABULARY]
    articles = []
    for index in range(len(items)):
        long = index >= len(items) - STAND_IN_LONG_ARTICLES
        count = STAND_IN_LONG_ARTICLE_WORDS if long else STAND_IN_SHORT_ARTICLE_WORDS
        articles.append(" ".join(rng.choice(words) for _ in range(count)) + ".")
    offsets, position = [], 0
    for index, article in enumerate(articles):
        offsets.append(
            {
                "manifest_index": index,
                "revision_id": int(items[index][1]),
                "start": position,
                "end": position + len(article),
            }
        )
        position += len(article) + 1
    corpus = "\n".join(articles)
    metadata = {
        "manifest": MANIFEST_NAME,
        "manifest_article_count": len(items),
        "fetched_article_count": len(items),
        "skipped_articles": [],
        "raw_bytes": len(corpus.encode("utf-8")),
        "validation_ratio": VALIDATION_RATIO,
        "article_offsets": offsets,
    }
    return {
        "corpus.txt": corpus.encode("utf-8"),
        "metadata.json": json.dumps(metadata).encode("utf-8"),
    }
