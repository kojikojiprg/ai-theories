"""評価窓(bits-per-byte を測る英文)の取得と、bits-per-byte の計算。

015 の評価窓と同じ手順で作る(015 の 6 章「データ」のセル)。

1. ``kojikojiprg/ai-theories-corpus-en-pretraining`` の ``corpus.txt`` を取得し、末尾 5% を検証の
   部分とする(008 の事前学習と同じ分割。モデルはこの部分を学習で見ていない)。
2. ``metadata.json`` の ``article_offsets`` から記事の境界を得て、検証の部分を記事ごとの区間に
   分ける(先頭の区間は記事の途中から)。
3. 区間ごとに符号化し、長さ ``8L`` の窓を先頭から切り出す(端数は捨てる)。どの窓も 1 つの記事の
   中に収まる。

本物のコーパスでは、窓は 147 個・12 記事になり、``sha256(windows.tobytes())`` の先頭 16 桁は
015 の印字(``EVAL_WINDOWS_HASH``)の ``fda0bc5f5ca5b332`` と一致する(``tests/hub/`` で確かめる)。

015 の ``load_wikipedia_corpus_with_fallback()`` は、Hub から取得できないときに Wikipedia API から
記事を取りに行く。アプリの起動時にそれが黙って起きないよう、ここでは ``corpus.txt`` と
``metadata.json`` を Hub から直接取得し、取得できなければ例外で起動を止める。取得した後の照合
(マニフェストの名前と記事数、バイト数、記事の境界の検証)は 015 と同じである。

起動時に持つのは、窓と付随の情報だけで、コーパスの全文は持たない。
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download

import src.data.text as text_module
from src.data.text import locate_wikipedia_article_spans, split_train_val_text
from src.data.tokenizer import BPEIDTokenizer

CORPUS_REPO_ID = "kojikojiprg/ai-theories-corpus-en-pretraining"
MANIFEST_NAME = "en_006_pretraining.json"
VALIDATION_RATIO = 0.05  # 008 と同じ分割(コーパスの末尾 5% が検証)
MAX_FACTOR = 8
"""評価窓の長さは ``MAX_FACTOR * L``(015 と同じ。L はモデルの学習長)。"""
WINDOWS_PER_ARTICLE = 2
"""窓の数を絞るとき、1 記事から使う窓の数(015 の ``select_windows`` と同じ)。"""
DEFAULT_NUM_WINDOWS = 16
"""画面の既定の窓の数(記事 8 本 x 2 窓)。"""
LOG2 = math.log(2.0)


@dataclass(frozen=True)
class EvaluationWindows:
    """起動時に作る評価窓。

    Attributes:
        windows: 評価窓のトークン列(形状 ``(窓の数, window_length)``、int64、CPU)。
        articles: 窓ごとの記事の番号(マニフェストの番号)。
        token_bytes: トークン ID から UTF-8 のバイト数への表(記号 1 文字 = 1 バイト)。
        sequence_length: モデルの学習長 L。
        window_length: 窓の長さ(``MAX_FACTOR * L``)。
    """

    windows: np.ndarray
    articles: tuple[int, ...]
    token_bytes: np.ndarray
    sequence_length: int
    window_length: int

    @property
    def num_windows(self) -> int:
        return len(self.windows)

    @property
    def num_articles(self) -> int:
        return len(set(self.articles))

    def window_hash(self, indices: list[int] | None = None) -> str:
        """``sha256(windows.tobytes())`` の先頭 16 桁(015 の ``EVAL_WINDOWS_HASH`` と同じ計算)。"""
        selected = self.windows if indices is None else self.windows[indices]
        return hashlib.sha256(np.ascontiguousarray(selected).tobytes()).hexdigest()[:16]

    def choice_counts(self) -> tuple[int, ...]:
        """画面で選べる窓の数(既定の数と、すべて)。"""
        return tuple(
            sorted({len(select_windows(self.articles, DEFAULT_NUM_WINDOWS)), self.num_windows})
        )


def select_windows(articles: tuple[int, ...] | list[int], max_windows: int | None) -> list[int]:
    """使う窓の番号(015 の ``select_windows`` と同じ規則)。

    ``max_windows`` が ``None`` か、窓の数以上ならすべて。そうでなければ、窓を
    ``WINDOWS_PER_ARTICLE`` 個以上持つ記事を先頭から ``max_windows // WINDOWS_PER_ARTICLE`` 本選び、
    それぞれ先頭の ``WINDOWS_PER_ARTICLE`` 個の窓を使う(記事をまたいで決定的に選ぶ)。
    """
    if max_windows is None or max_windows >= len(articles):
        return list(range(len(articles)))
    by_article: dict[int, list[int]] = {}
    for i, article in enumerate(articles):
        by_article.setdefault(article, []).append(i)
    eligible = [indices for indices in by_article.values() if len(indices) >= WINDOWS_PER_ARTICLE]
    chosen = [
        i
        for indices in eligible[: max_windows // WINDOWS_PER_ARTICLE]
        for i in indices[:WINDOWS_PER_ARTICLE]
    ]
    return sorted(chosen)


def token_byte_lengths(tokenizer: BPEIDTokenizer) -> np.ndarray:
    """トークン ID から UTF-8 のバイト数への表(バイトレベル BPE: 記号 1 文字 = 1 バイト)。"""
    return np.array(
        [len(tokenizer.id_to_symbol[i]) for i in range(tokenizer.vocab_size)], dtype=np.int64
    )


def build_evaluation_windows(
    corpus_text: str,
    spans: list[dict],
    validation_start: int,
    tokenizer: BPEIDTokenizer,
    sequence_length: int,
) -> EvaluationWindows:
    """検証の部分を記事ごとの区間に分け、区間ごとに符号化して長さ ``8L`` の窓を切り出す。

    015 の ``build_evaluation_windows`` と同じ手順(区間の連結が検証の部分に戻ること、符号化が
    可逆であること、バイト数の合計が合うことを確かめる)。
    """
    window_length = MAX_FACTOR * sequence_length
    token_bytes = token_byte_lengths(tokenizer)
    segments = [
        (span["manifest_index"], corpus_text[max(span["start"], validation_start) : span["end"]])
        for span in spans
    ]
    if "\n".join(t for _, t in segments) != corpus_text[validation_start:]:
        raise ValueError("記事ごとの区間を連結しても、検証の部分にならない")
    windows: list[list[int]] = []
    articles: list[int] = []
    for index, segment in segments:
        ids = tokenizer.encode(segment)
        if tokenizer.decode(ids) != segment:
            raise ValueError(f"記事 {index}: 符号化が可逆でない")
        if int(token_bytes[ids].sum()) != len(segment.encode("utf-8")):
            raise ValueError(
                f"記事 {index}: トークンのバイト数の合計が、文字列のバイト数と合わない"
            )
        for offset in range(0, len(ids) // window_length * window_length, window_length):
            windows.append(ids[offset : offset + window_length])
            articles.append(index)
    if not windows:
        raise ValueError(f"長さ {window_length} の評価窓を 1 つも作れない")
    return EvaluationWindows(
        windows=np.array(windows, dtype=np.int64),
        articles=tuple(articles),
        token_bytes=token_bytes,
        sequence_length=sequence_length,
        window_length=window_length,
    )


def load_evaluation_windows(tokenizer: BPEIDTokenizer, sequence_length: int) -> EvaluationWindows:
    """Hub からコーパスを取得して、評価窓を作る(起動時に 1 回だけ呼ぶ)。

    Raises:
        ValueError: 取得したコーパスが、想定のマニフェスト・バイト数・分割と合わないとき。
    """
    corpus_path = hf_hub_download(CORPUS_REPO_ID, "corpus.txt", repo_type="dataset")
    metadata_path = hf_hub_download(CORPUS_REPO_ID, "metadata.json", repo_type="dataset")
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    manifest_path = Path(text_module.__file__).parent / "wikipedia_manifests" / MANIFEST_NAME
    manifest_count = len(json.loads(manifest_path.read_text(encoding="utf-8")))
    if metadata.get("manifest") != MANIFEST_NAME or metadata.get("manifest_article_count") != (
        manifest_count
    ):
        raise ValueError(
            f"{CORPUS_REPO_ID} のマニフェスト({metadata.get('manifest')!r}、"
            f"{metadata.get('manifest_article_count')} 記事)が、"
            f"{MANIFEST_NAME}({manifest_count} 記事)と違う"
        )
    if metadata.get("validation_ratio") not in (None, VALIDATION_RATIO):
        raise ValueError(f"検証の割合が {VALIDATION_RATIO} と違う: {metadata['validation_ratio']}")
    corpus_text = Path(corpus_path).read_text(encoding="utf-8")
    if len(corpus_text.encode("utf-8")) != metadata["raw_bytes"]:
        raise ValueError("取得したコーパスのバイト数が metadata.json と合わない(取得の破損)")
    train_text, _ = split_train_val_text(corpus_text, VALIDATION_RATIO)
    validation_start = len(train_text)
    # metadata.json の article_offsets を検証して使う(Wikipedia API は使わない)
    spans, source = locate_wikipedia_article_spans(
        corpus_text,
        "en",
        cache_dir=Path("."),
        manifest_path=manifest_path,
        metadata_path=metadata_path,
        start_position=validation_start,
    )
    if source != "metadata":
        raise ValueError(f"{CORPUS_REPO_ID} の metadata.json に article_offsets がない")
    return build_evaluation_windows(
        corpus_text, spans, validation_start, tokenizer, sequence_length
    )


def split_into_chunks(windows: np.ndarray, sequence_length: int) -> np.ndarray:
    """長さ ``8L`` の窓を、長さ L の重ならない区間に分ける(015 の実験 D の ``CHUNKS`` と同じ)。"""
    return windows.reshape(-1, sequence_length)


def chunk_target_bytes(chunks: np.ndarray, token_bytes: np.ndarray) -> np.ndarray:
    """区間ごとの、予測の対象(位置 1 以降)のトークンのバイト数(形状 ``(区間, L - 1)``)。"""
    return token_bytes[chunks[:, 1:]]


def bits_per_byte(losses_nats: np.ndarray, target_bytes: np.ndarray) -> float:
    """損失(nats、``target_bytes`` と同じ形状)の合計を、ビットに直して対象のバイト数で割る。"""
    if losses_nats.shape != target_bytes.shape:
        raise ValueError(f"損失 {losses_nats.shape} とバイト数 {target_bytes.shape} の形状が違う")
    return float(losses_nats.sum() / LOG2 / target_bytes.sum())


def token_losses(model: torch.nn.Module, chunks: torch.Tensor, batch_size: int = 64) -> np.ndarray:
    """区間ごと・位置ごとの次のトークンの損失(nats。形状 ``(区間, 長さ - 1)``)。

    ``chunks`` はモデルと同じデバイスに置いた int64 のテンソル。015 の ``token_losses`` と同じ計算。
    """
    rows = []
    with torch.no_grad():
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            logits = model(batch)[:, :-1]
            losses = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1), reduction="none"
            ).view(batch.size(0), -1)
            rows.append(losses.float().cpu().numpy().astype(np.float64))
    return np.concatenate(rows)
