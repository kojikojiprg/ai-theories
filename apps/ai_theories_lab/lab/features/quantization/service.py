"""量子化のタブ(013 量子化の基礎)の処理。

013 の重みの量子化(``src/quantization/``)をそのまま使う。

- 対象は ``model.blocks`` の中の線形層(注意機構の射影と、SwiGLU の 3 つの射影)。トークン埋め込みと、
  それと重みを共有する出力層(``lm_head``)は量子化しない(013 と同じ)。
- 量子化したモデルは、選んだときに、起動時に読み込んだ FP32 のモデルを **複製して** 作る
  (``build_quantized_model``)。元のモデルは変えない。キャッシュは持たない。
- **この実装は速くならず、計算時のメモリも減らない。** ``QuantizedLinear`` は forward のたびに重みを
  FP32 に戻してから行列積を計算する(重みのみの量子化で decode が速くなる理由は、013 の理論の節)。

示す量は 3 つ。

1. 格納するバイト数: 実際に格納しているバイト数(``QuantizedLinear.storage_bytes()``。この実装は
   4 ビットだけを 2 つずつ 1 バイトにパックし、それ以外のビット幅は 1 要素 1 バイトで持つ)と、
   理論の値(``theoretical_storage_bits``。b ビットの符号をすき間なく詰めた場合)。
2. 評価窓の bits-per-byte: 015 と同じ評価窓を長さ L の区間に分け、2 つのモデルで測る。
3. 貪欲法の生成での、元のモデルとのトークンの一致率: 各窓の先頭 ``PROMPT_TOKENS`` トークンを書き出し
   にして、``NEW_TOKENS`` トークンを生成し、最初に分かれるまでに一致したトークン数を数える
   (分かれた後は文脈が違うので、位置ごとの一致は数えない)。
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch

from lab.core.artifacts import LoadedModel
from lab.core.evaluation import (
    EvaluationWindows,
    bits_per_byte,
    chunk_target_bytes,
    select_windows,
    split_into_chunks,
    token_losses,
)
from src.models.gpt import GPTLanguageModel
from src.quantization.quantize import DOUBLE_QUANTIZATION_BLOCK_SIZE
from src.quantization.quantized_linear import QuantizedLinear, quantize_linear_layers

METHODS = ("absmax", "zero_point", "nf4")
GRANULARITIES = ("tensor", "channel", "block")
BLOCK_SIZES = (32, 64, 128, 256)
MIN_BITS, MAX_BITS = 2, 8
NF4_BITS = 4
MODEL_KEYS = ("main", "gqa")
"""量子化して比べるモデル(評価窓は事前学習のコーパスなので、指示データで学習した版は除く)。"""
PROMPT_TOKENS = 64
NEW_TOKENS = 64
SCALE_BITS = 32  # FP32 のスケール・二重量子化の第 2 段のスケールと平均
ZERO_POINT_BITS = 8  # uint8 のゼロ点
DOUBLE_QUANTIZATION_CODE_BITS = 8  # 二重量子化の第 1 段の符号(8 ビット)
FP32_BYTES = 4


@dataclass(frozen=True)
class QuantizationSettings:
    """量子化の設定(画面で選ぶもの)。

    Attributes:
        method: ``"absmax"``・``"zero_point"``・``"nf4"``。
        bits: ビット幅(2〜8。NF4 は 4 のみ)。
        granularity: ``"tensor"``・``"channel"``・``"block"``。
        block_size: ブロック単位のときのブロックの大きさ(それ以外は ``None``)。
        double_quantization: スケールを二重量子化するか(NF4 のみ)。
    """

    method: str
    bits: int
    granularity: str
    block_size: int | None
    double_quantization: bool

    def quantize_kwargs(self) -> dict:
        """``quantize_weight`` に渡す引数。"""
        return {
            "method": self.method,
            "bits": self.bits,
            "granularity": self.granularity,
            "block_size": self.block_size,
            "double_quantization": self.double_quantization,
        }

    def label(self) -> str:
        """表示用の短い名前(例: ``NF4・4 ビット・ブロック 64・二重量子化``)。"""
        names = {"absmax": "absmax", "zero_point": "zero point", "nf4": "NF4"}
        granularity = {"tensor": "テンソル単位", "channel": "チャネル単位"}.get(
            self.granularity, f"ブロック {self.block_size}"
        )
        parts = [names[self.method], f"{self.bits} ビット", granularity]
        if self.double_quantization:
            parts.append("二重量子化")
        return "・".join(parts)


def make_settings(
    method: str, bits: float | int, granularity: str, block_size: float | int, double: bool
) -> QuantizationSettings:
    """画面の値(スライダーは float で届く)から設定を作る。ブロック単位以外では大きさを捨てる。"""
    return QuantizationSettings(
        method=method,
        bits=int(bits),
        granularity=granularity,
        block_size=int(block_size) if granularity == "block" else None,
        double_quantization=bool(double),
    )


def check_quantization_request(
    settings: QuantizationSettings,
    model_key: str,
    num_windows: int,
    evaluation: EvaluationWindows,
) -> None:
    """量子化の要求を、GPU を使わずに検査する。

    Raises:
        ValueError: 誤った設定(画面のメッセージにする)。
    """
    if settings.method not in METHODS:
        raise ValueError(
            f"未知の方式です: {settings.method!r}。{', '.join(METHODS)} から選んでください。"
        )
    if not MIN_BITS <= settings.bits <= MAX_BITS:
        raise ValueError(
            f"ビット幅は {MIN_BITS}〜{MAX_BITS} にしてください(指定: {settings.bits})。"
        )
    if settings.method == "nf4" and settings.bits != NF4_BITS:
        raise ValueError(
            "NF4 は 4 ビットの符号語(16 個)で定義されるので、"
            f"ビット幅は {NF4_BITS} にしてください。"
        )
    if settings.double_quantization and settings.method != "nf4":
        raise ValueError(
            "二重量子化は、NF4 のスケール(ブロックの max|w|)を量子化するものです。"
            "方式を NF4 にするか、二重量子化を外してください。"
        )
    if settings.granularity not in GRANULARITIES:
        raise ValueError(f"未知の粒度です: {settings.granularity!r}。")
    if settings.granularity == "block" and settings.block_size not in BLOCK_SIZES:
        raise ValueError(
            f"ブロックの大きさは {', '.join(map(str, BLOCK_SIZES))} から選んでください。"
        )
    if model_key not in MODEL_KEYS:
        raise ValueError(
            f"量子化できるモデルは {', '.join(MODEL_KEYS)} です(指定: {model_key!r})。"
        )
    if num_windows not in evaluation.choice_counts():
        raise ValueError(
            f"評価窓の数は {', '.join(map(str, evaluation.choice_counts()))} から選んでください。"
        )


def build_quantized_model(
    model: GPTLanguageModel, settings: QuantizationSettings
) -> GPTLanguageModel:
    """``model`` を複製し、``blocks`` の中の線形層を量子化したモデルを返す(元のモデルは変えない)。

    長い文脈のタブ(015)も、量子化したモデルをこの関数で作る。
    """
    quantized = copy.deepcopy(model)
    quantize_linear_layers(quantized.blocks, **settings.quantize_kwargs())
    quantized.eval()
    return quantized


def theoretical_storage_bits(
    method: str,
    bits: int,
    num_elements: int,
    num_groups: int,
    double_quantization: bool,
    double_quantization_block_size: int = DOUBLE_QUANTIZATION_BLOCK_SIZE,
) -> int:
    """符号を b ビットですき間なく詰めた場合の、1 つの重み行列の格納ビット数(013 の閉形式)。

    符号 b N に、スケール(FP32 を G 個。二重量子化では 8 ビットの符号 G 個と、FP32 のスケール
    ceil(G / B_2) 個と平均 1 個)と、ゼロ点(``uint8`` を G 個)を足す。b = 4・8 では、
    ``compute_quantized_storage_bytes()`` の 8 倍と一致する。
    """
    total = bits * num_elements
    if double_quantization:
        total += DOUBLE_QUANTIZATION_CODE_BITS * num_groups
        total += SCALE_BITS * math.ceil(num_groups / double_quantization_block_size) + SCALE_BITS
    else:
        total += SCALE_BITS * num_groups
    if method == "zero_point":
        total += ZERO_POINT_BITS * num_groups
    return total


@dataclass(frozen=True)
class StorageSummary:
    """量子化した線形層の格納の集計(``blocks`` の中の線形層だけ)。

    Attributes:
        num_layers: 量子化した線形層の数。
        num_parameters: 量子化した重みの要素数。
        original_bytes: 元の FP32 の重みのバイト数(``4 N``)。
        stored_bytes: 実際に格納しているバイト数(``storage_bytes()`` の合計)。
        theoretical_bits: 符号をすき間なく詰めた場合の格納ビット数(``theoretical_storage_bits``)。
    """

    num_layers: int
    num_parameters: int
    original_bytes: int
    stored_bytes: int
    theoretical_bits: int

    @property
    def stored_bits_per_parameter(self) -> float:
        return 8 * self.stored_bytes / self.num_parameters

    @property
    def theoretical_bits_per_parameter(self) -> float:
        return self.theoretical_bits / self.num_parameters


def summarize_storage(quantized: GPTLanguageModel) -> StorageSummary:
    """量子化したモデルの ``blocks`` の中の ``QuantizedLinear`` の格納を集計する。"""
    layers = [m for m in quantized.blocks.modules() if isinstance(m, QuantizedLinear)]
    num_parameters = stored = theoretical = 0
    for layer in layers:
        weight = layer.quantized_weight()
        num_parameters += weight.num_elements
        stored += layer.storage_bytes()
        double = weight.double_quantized_scale is not None
        theoretical += theoretical_storage_bits(
            weight.method,
            weight.bits,
            weight.num_elements,
            weight.num_groups,
            double,
            weight.double_quantized_scale.block_size if double else DOUBLE_QUANTIZATION_BLOCK_SIZE,
        )
    return StorageSummary(
        num_layers=len(layers),
        num_parameters=num_parameters,
        original_bytes=FP32_BYTES * num_parameters,
        stored_bytes=stored,
        theoretical_bits=theoretical,
    )


def prefix_agreement(original: np.ndarray, other: np.ndarray) -> np.ndarray:
    """行ごとに、先頭から最初に分かれるまでに一致したトークン数(形状 ``(行,)``)。"""
    if original.shape != other.shape:
        raise ValueError(f"形状が違う: {original.shape} と {other.shape}")
    different = original != other
    first = np.where(different.any(axis=1), different.argmax(axis=1), original.shape[1])
    return first.astype(np.int64)


@dataclass(frozen=True)
class QuantizationResult:
    """量子化の結果(画面の表示に使う値だけ。``@gpu`` の関数の戻り値)。

    Attributes:
        settings: 量子化の設定。
        model_key: 量子化したモデル。
        num_windows: 使った評価窓の数。
        num_articles: 使った評価窓の記事の数。
        num_chunks: bits-per-byte を測った長さ L の区間の数。
        sequence_length: 区間の長さ L。
        storage: 格納の集計。
        original_bits_per_byte: 元のモデルの bits-per-byte。
        quantized_bits_per_byte: 量子化したモデルの bits-per-byte。
        agreement: 書き出しごとの、最初に分かれるまでに一致したトークン数。
        new_tokens: 書き出しごとに生成したトークン数。
    """

    settings: QuantizationSettings
    model_key: str
    num_windows: int
    num_articles: int
    num_chunks: int
    sequence_length: int
    storage: StorageSummary
    original_bits_per_byte: float
    quantized_bits_per_byte: float
    agreement: tuple[int, ...]
    new_tokens: int

    @property
    def agreement_rate(self) -> float:
        """一致率 = 最初に分かれるまでに一致したトークン数の合計 / 生成したトークン数の合計。"""
        return sum(self.agreement) / (self.new_tokens * len(self.agreement))


def greedy_continuations(model: GPTLanguageModel, prompts: torch.Tensor) -> np.ndarray:
    """書き出しをまとめて 1 バッチで、貪欲法(KV キャッシュあり)で続きを生成する。"""
    with torch.no_grad():
        output = model.generate(prompts, NEW_TOKENS, temperature=0.0, use_cache=True)
    return output[:, prompts.size(1) :].cpu().numpy()


def evaluate_quantization(
    loaded: LoadedModel,
    evaluation: EvaluationWindows,
    device: torch.device,
    settings: QuantizationSettings,
    num_windows: int,
) -> QuantizationResult:
    """量子化したモデルを作り、元のモデルと 3 つの量で比べる(GPU を使う。検査済みの入力で呼ぶ)。"""
    indices = select_windows(evaluation.articles, num_windows)
    windows = evaluation.windows[indices]
    chunks = split_into_chunks(windows, evaluation.sequence_length)
    target_bytes = chunk_target_bytes(chunks, evaluation.token_bytes)
    chunk_tensor = torch.as_tensor(chunks, device=device)
    prompts = torch.as_tensor(np.ascontiguousarray(windows[:, :PROMPT_TOKENS]), device=device)

    original = loaded.model
    quantized = build_quantized_model(original, settings)
    original_bits = bits_per_byte(token_losses(original, chunk_tensor), target_bytes)
    quantized_bits = bits_per_byte(token_losses(quantized, chunk_tensor), target_bytes)
    agreement = prefix_agreement(
        greedy_continuations(original, prompts), greedy_continuations(quantized, prompts)
    )
    return QuantizationResult(
        settings=settings,
        model_key=loaded.spec.key,
        num_windows=len(indices),
        num_articles=len({evaluation.articles[i] for i in indices}),
        num_chunks=len(chunks),
        sequence_length=evaluation.sequence_length,
        storage=summarize_storage(quantized),
        original_bits_per_byte=original_bits,
        quantized_bits_per_byte=quantized_bits,
        agreement=tuple(int(a) for a in agreement),
        new_tokens=NEW_TOKENS,
    )
