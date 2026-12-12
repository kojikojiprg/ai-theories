"""量子化のタブの画面(013 量子化の基礎)。

処理は ``service.py`` にあり、ここは画面の組み立てと、処理の結果の表示用の整形だけを行う。
"""

from __future__ import annotations

import gradio as gr

from lab.core.artifacts import Resources
from lab.core.device import gpu
from lab.core.evaluation import DEFAULT_NUM_WINDOWS
from lab.features.quantization.service import (
    BLOCK_SIZES,
    MAX_BITS,
    MIN_BITS,
    MODEL_KEYS,
    NEW_TOKENS,
    PROMPT_TOKENS,
    QuantizationResult,
    QuantizationSettings,
    check_quantization_request,
    evaluate_quantization,
    make_settings,
)
from lab.ui.layout import Page
from lab.ui.links import notebook_link
from lab.ui.markdown import items, paragraphs

PAGE_TITLE = "量子化 / Quantization"

# @spaces.GPU の duration(秒)。量子化と、評価窓の forward・64 トークンの生成を 2 回ずつ。
QUANTIZATION_GPU_SECONDS = 60

METHOD_CHOICES = [
    ("absmax(対称) / Absmax", "absmax"),
    ("zero point(非対称) / Zero point", "zero_point"),
    ("NF4(4 ビットの NormalFloat)", "nf4"),
]
GRANULARITY_CHOICES = [
    ("テンソル単位 / Per tensor", "tensor"),
    ("チャネル単位 / Per channel", "channel"),
    ("ブロック単位 / Per block", "block"),
]


def quantization_markdown(num_windows: int, num_articles: int, sequence_length: int) -> str:
    """タブの説明(何を量子化し、何を測るか、速くならないこと)。"""
    return paragraphs(
        f"{notebook_link('013')} の重みの量子化(Quantization)で、モデルの線形層の重みを"
        "少ないビット数の符号に置き換え、元のモデルと比べます。"
        "量子化するのは、各層の注意機構の射影と、SwiGLU の 3 つの射影です。"
        "トークン埋め込みと、それと重みを共有する出力層は量子化しません。",
        "**示す量**",
        items(
            "**格納するバイト数**: この実装が実際に格納しているバイト数と、"
            "b ビットの符号をすき間なく詰めた場合の理論の値。"
            "この実装は 4 ビットだけを 2 つずつ 1 バイトに詰め、それ以外の"
            "ビット幅(2・3・5〜8)は 1 要素を 1 バイトで持つので、実際の値は理論より大きくなります"
            "(8 ビットでは一致します)。",
            f"**評価窓の bits-per-byte**: {notebook_link('015')} と同じ評価窓"
            f"(英語 Wikipedia の検証用の記事。最大 {num_windows} 窓・{num_articles} 記事)を、"
            f"長さ L = {sequence_length} の区間に"
            "分けて測ります。値が小さいほど、次のトークンをよく予測できています。",
            f"**トークンの一致率**: 各窓の先頭 {PROMPT_TOKENS} トークンを書き出しにして、"
            f"元のモデルと量子化したモデルで、それぞれ貪欲法で {NEW_TOKENS} トークンを生成します。"
            "最初に分かれるまでに一致したトークン数の合計を、生成したトークン数の合計で割った値です"
            "(分かれた後は文脈が違うので、位置ごとの一致は数えません)。",
        ),
        "**この実装は速くならず、計算時のメモリも減りません。** 量子化した線形層は、forward の"
        "たびに重みを FP32 に戻してから行列積を計算するためです。重みだけを量子化して decode が"
        "速くなるのは、重みを読み出すメモリの転送量が減るからで、それには量子化したまま計算する"
        "専用のカーネルが要ります(013 の理論の節)。ここで確かめられるのは、格納の大きさと、"
        "予測の質がどれだけ変わるかです。",
    )


def format_quantization_result(result: QuantizationResult) -> str:
    """結果を Markdown の表にする。"""
    storage = result.storage
    difference = result.quantized_bits_per_byte - result.original_bits_per_byte
    matched, total = sum(result.agreement), result.new_tokens * len(result.agreement)
    return paragraphs(
        f"### `{result.model_key}` を {result.settings.label()} で量子化",
        "| | 元のモデル(FP32) | 量子化したモデル |\n"
        "|---|---|---|\n"
        f"| 線形層の格納(実際) | {storage.original_bytes / 2**20:.2f} MiB(32 ビット / パラメータ) |"
        f" {storage.stored_bytes / 2**20:.2f} MiB({storage.stored_bits_per_parameter:.3f} ビット"
        " / パラメータ) |\n"
        f"| 線形層の格納(理論) | 同上 | {storage.theoretical_bits / 8 / 2**20:.2f} MiB"
        f"({storage.theoretical_bits_per_parameter:.3f} ビット / パラメータ) |\n"
        f"| 評価窓の bits-per-byte | {result.original_bits_per_byte:.4f} |"
        f" {result.quantized_bits_per_byte:.4f}(差 {difference:+.4f}) |\n"
        f"| トークンの一致率 | (基準) | {result.agreement_rate:.3f}({matched:,} / {total:,}) |",
        items(
            f"量子化した線形層: {storage.num_layers} 個・{storage.num_parameters:,} パラメータ"
            f"(格納は元の {storage.stored_bytes / storage.original_bytes:.1%}、理論は "
            f"{storage.theoretical_bits / 8 / storage.original_bytes:.1%})。",
            f"評価窓: {result.num_windows} 窓・{result.num_articles} 記事"
            f"(長さ {result.sequence_length} の区間 {result.num_chunks} 個)。",
            f"一致率の書き出し: {len(result.agreement)} 個。最初に分かれるまでの長さは、最短 "
            f"{min(result.agreement)}・最長 {max(result.agreement)} トークン"
            f"({result.new_tokens} は最後まで一致)。",
        ),
    )


def build_page(resources: Resources) -> None:
    """量子化のページを、``gr.Tab`` の中に組み立てる。"""
    evaluation = resources.evaluation
    window_counts = list(evaluation.choice_counts())

    @gpu(duration=QUANTIZATION_GPU_SECONDS)
    def quantize_on_gpu(
        settings: QuantizationSettings, model_key: str, num_windows: int
    ) -> QuantizationResult:
        """検査済みの設定で量子化し、元のモデルと比べる(計算だけを行う)。"""
        return evaluate_quantization(
            resources.models[model_key], evaluation, resources.device, settings, num_windows
        )

    def quantize_model(
        method: str,
        bits: float,
        granularity: str,
        block_size: float,
        double_quantization: bool,
        model_key: str,
        num_windows: float,
    ) -> str:
        """量子化して比べる。入力の検査(GPU を使わない)を先に行い、誤りは ``gr.Error``。"""
        settings = make_settings(method, bits, granularity, block_size, double_quantization)
        try:
            check_quantization_request(settings, model_key, int(num_windows), evaluation)
        except ValueError as error:
            raise gr.Error(str(error)) from error
        return format_quantization_result(quantize_on_gpu(settings, model_key, int(num_windows)))

    def update_for_method(method: str) -> tuple[gr.Slider, gr.Checkbox]:
        """NF4 ではビット幅を 4 に固定し、二重量子化を選べるようにする。"""
        if method == "nf4":
            return gr.Slider(value=4, interactive=False), gr.Checkbox(interactive=True)
        return gr.Slider(interactive=True), gr.Checkbox(value=False, interactive=False)

    gr.Markdown(
        quantization_markdown(
            evaluation.num_windows, evaluation.num_articles, evaluation.sequence_length
        )
    )
    with gr.Row():
        with gr.Column():
            method = gr.Radio(choices=METHOD_CHOICES, value="nf4", label="方式 / Method")
            bits = gr.Slider(
                MIN_BITS,
                MAX_BITS,
                value=4,
                step=1,
                interactive=False,
                label="ビット幅 b / Bits(NF4 は 4 のみ)",
            )
            granularity = gr.Radio(
                choices=GRANULARITY_CHOICES, value="block", label="粒度 / Granularity"
            )
            block_size = gr.Dropdown(
                choices=list(BLOCK_SIZES),
                value=64,
                label="ブロックの大きさ B(ブロック単位のとき) / Block size",
            )
            double_quantization = gr.Checkbox(
                value=False, label="二重量子化(NF4 のみ) / Double quantization"
            )
            model_key = gr.Radio(choices=list(MODEL_KEYS), value="main", label="モデル / Model")
            num_windows = gr.Radio(
                choices=window_counts,
                value=DEFAULT_NUM_WINDOWS
                if DEFAULT_NUM_WINDOWS in window_counts
                else window_counts[0],
                label="評価窓の数 / Evaluation windows",
            )
            run_button = gr.Button("量子化して比べる / Quantize and compare", variant="primary")
        with gr.Column():
            report = gr.Markdown()

    method.change(
        update_for_method, [method], [bits, double_quantization], api_visibility="private"
    )
    run_button.click(
        quantize_model,
        inputs=[method, bits, granularity, block_size, double_quantization, model_key, num_windows],
        outputs=report,
        api_name="quantize_model",
    )


PAGE = Page(PAGE_TITLE, build_page)
