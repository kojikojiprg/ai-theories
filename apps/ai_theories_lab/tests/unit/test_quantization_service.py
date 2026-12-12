"""量子化のタブの処理(``lab/features/quantization/service.py``)の試験(乱数の重みの代替を使う)。

重みが乱数なので、bits-per-byte や一致率の値そのものには意味がない。確かめるのは、格納の
計算が 013 の閉形式と合うこと、量子化の範囲、元のモデルを変えないこと、量の向きである。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lab.core.artifacts import Resources
from lab.features.quantization.service import (
    BLOCK_SIZES,
    NEW_TOKENS,
    QuantizationSettings,
    build_quantized_model,
    check_quantization_request,
    evaluate_quantization,
    make_settings,
    prefix_agreement,
    summarize_storage,
    theoretical_storage_bits,
)
from src.quantization.quantize import compute_quantized_storage_bytes
from src.quantization.quantized_linear import QuantizedLinear

SETTINGS_4_AND_8_BITS = [
    QuantizationSettings("absmax", 8, "tensor", None, False),
    QuantizationSettings("absmax", 8, "channel", None, False),
    QuantizationSettings("absmax", 4, "block", 64, False),
    QuantizationSettings("zero_point", 8, "block", 128, False),
    QuantizationSettings("zero_point", 4, "channel", None, False),
    QuantizationSettings("nf4", 4, "block", 64, False),
    QuantizationSettings("nf4", 4, "block", 64, True),
    QuantizationSettings("nf4", 4, "tensor", None, False),
]


def _linear_names(model: torch.nn.Module) -> list[str]:
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]


@pytest.mark.parametrize("settings", SETTINGS_4_AND_8_BITS, ids=lambda s: s.label())
def test_storage_matches_the_closed_form_of_013(
    resources: Resources, settings: QuantizationSettings
) -> None:
    """4・8 ビットでは、実際の格納も理論の値も ``compute_quantized_storage_bytes`` と一致する。"""
    quantized = build_quantized_model(resources.models["main"].model, settings)
    expected = 0
    for layer in quantized.blocks.modules():
        if not isinstance(layer, QuantizedLinear):
            continue
        weight = layer.quantized_weight()
        double = weight.double_quantized_scale
        closed_form = compute_quantized_storage_bytes(
            weight.num_elements,
            weight.bits,
            weight.num_groups,
            zero_point=settings.method == "zero_point",
            double_quantization_block_size=double.block_size if double is not None else None,
        )
        assert layer.storage_bytes() == closed_form
        assert (
            theoretical_storage_bits(
                weight.method,
                weight.bits,
                weight.num_elements,
                weight.num_groups,
                double is not None,
                double.block_size if double is not None else 0,
            )
            == 8 * closed_form
        )
        expected += closed_form
    storage = summarize_storage(quantized)
    assert storage.stored_bytes == expected
    assert storage.theoretical_bits == 8 * expected


def test_bits_other_than_4_are_stored_one_byte_per_element(resources: Resources) -> None:
    """2・3 ビットなどは 1 要素 1 バイトで持つので、実際の格納が理論の値より大きい。"""
    settings = QuantizationSettings("absmax", 3, "channel", None, False)
    storage = summarize_storage(build_quantized_model(resources.models["main"].model, settings))
    assert storage.stored_bytes > storage.theoretical_bits / 8
    assert storage.theoretical_bits_per_parameter == pytest.approx(
        3 + 32 * (storage.stored_bytes - storage.num_parameters) / 4 / storage.num_parameters
    )


def test_only_the_linear_layers_in_the_blocks_are_quantized(resources: Resources) -> None:
    model = resources.models["main"].model
    quantized = build_quantized_model(model, QuantizationSettings("nf4", 4, "block", 64, False))
    block_linears = _linear_names(model.blocks)
    assert block_linears  # 注意機構の射影と SwiGLU の射影
    for name in block_linears:
        assert isinstance(quantized.blocks.get_submodule(name), QuantizedLinear), name
    assert summarize_storage(quantized).num_layers == len(block_linears)
    # トークン埋め込みと、それと重みを共有する出力層は量子化しない
    assert type(quantized.token_embedding) is torch.nn.Embedding
    assert type(quantized.lm_head) is torch.nn.Linear
    assert quantized.lm_head.weight is quantized.token_embedding.weight
    assert torch.equal(quantized.token_embedding.weight, model.token_embedding.weight)


def test_the_original_model_is_not_changed(resources: Resources) -> None:
    model = resources.models["gqa"].model
    before = {k: v.clone() for k, v in model.state_dict().items()}
    linears = _linear_names(model.blocks)
    build_quantized_model(model, QuantizationSettings("absmax", 2, "tensor", None, False))
    after = model.state_dict()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert _linear_names(model.blocks) == linears


def test_fewer_bits_move_the_bits_per_byte_further(resources: Resources) -> None:
    """8 ビットの差は小さく、2 ビットの差より小さい(量子化の誤差の大きさの向き)。"""
    loaded = resources.models["main"]
    results = {
        bits: evaluate_quantization(
            loaded,
            resources.evaluation,
            resources.device,
            QuantizationSettings("absmax", bits, "channel", None, False),
            16,
        )
        for bits in (8, 2)
    }
    gaps = {
        bits: abs(r.quantized_bits_per_byte - r.original_bits_per_byte)
        for bits, r in results.items()
    }
    assert gaps[8] < gaps[2]
    assert results[8].original_bits_per_byte == results[2].original_bits_per_byte
    assert results[8].agreement_rate >= results[2].agreement_rate


def test_the_result_counts_windows_chunks_and_tokens(resources: Resources) -> None:
    evaluation = resources.evaluation
    result = evaluate_quantization(
        resources.models["main"],
        evaluation,
        resources.device,
        QuantizationSettings("nf4", 4, "block", 64, True),
        16,
    )
    assert result.num_windows == 16
    assert result.num_articles == 8
    assert result.num_chunks == 16 * evaluation.window_length // evaluation.sequence_length
    assert len(result.agreement) == 16
    assert all(0 <= a <= NEW_TOKENS for a in result.agreement)
    assert 0.0 <= result.agreement_rate <= 1.0
    all_windows = evaluate_quantization(
        resources.models["main"],
        evaluation,
        resources.device,
        QuantizationSettings("absmax", 8, "tensor", None, False),
        evaluation.num_windows,
    )
    assert all_windows.num_windows == evaluation.num_windows


def test_prefix_agreement_counts_until_the_first_difference() -> None:
    original = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [5, 6, 7, 8]])
    other = np.array([[1, 2, 3, 4], [1, 9, 3, 4], [0, 6, 7, 8]])
    assert prefix_agreement(original, other).tolist() == [4, 1, 0]
    with pytest.raises(ValueError, match="形状"):
        prefix_agreement(original, other[:, :3])


def test_make_settings_drops_the_block_size_unless_per_block() -> None:
    assert make_settings("absmax", 8.0, "channel", 64, False).block_size is None
    assert make_settings("nf4", 4.0, "block", 128.0, True) == QuantizationSettings(
        "nf4", 4, "block", 128, True
    )


@pytest.mark.parametrize(
    ("settings", "model_key", "num_windows", "message"),
    [
        (QuantizationSettings("nf4", 8, "block", 64, False), "main", 16, "NF4 は 4 ビット"),
        (QuantizationSettings("absmax", 1, "tensor", None, False), "main", 16, "ビット幅は"),
        (QuantizationSettings("absmax", 9, "tensor", None, False), "main", 16, "ビット幅は"),
        (QuantizationSettings("absmax", 8, "tensor", None, True), "main", 16, "二重量子化"),
        (QuantizationSettings("int", 8, "tensor", None, False), "main", 16, "未知の方式"),
        (QuantizationSettings("absmax", 8, "row", None, False), "main", 16, "未知の粒度"),
        (QuantizationSettings("absmax", 8, "block", 48, False), "main", 16, "ブロックの大きさ"),
        (QuantizationSettings("absmax", 8, "tensor", None, False), "sft-synthetic", 16, "モデル"),
        (QuantizationSettings("absmax", 8, "tensor", None, False), "main", 5, "評価窓の数"),
    ],
)
def test_the_check_rejects_wrong_settings(
    resources: Resources,
    settings: QuantizationSettings,
    model_key: str,
    num_windows: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        check_quantization_request(settings, model_key, num_windows, resources.evaluation)


@pytest.mark.parametrize("block_size", BLOCK_SIZES)
def test_the_check_accepts_every_block_size(resources: Resources, block_size: int) -> None:
    settings = QuantizationSettings("nf4", 4, "block", block_size, True)
    check_quantization_request(settings, "main", 16, resources.evaluation)
