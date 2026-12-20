"""Local web demo for the five AFQMC matching methods."""

import time
from pathlib import Path

import gradio as gr

from compare import infer

METHODS = [
    ("tfidf", "TF-IDF 余弦"),
    ("svm", "TF-IDF + SVM"),
    ("siamese", "Siamese-BiLSTM"),
    ("bert", "轻量中文预训练模型"),
    ("qwen", "Qwen3-4B 零样本"),
]

CSS = """
.gradio-container {max-width: 1120px !important; margin: auto !important;}
.hero {background: linear-gradient(125deg,#153e69,#2778b8);color:white;padding:32px 38px;border-radius:20px;margin:12px 0 24px;}
.hero h1 {font-size:30px;margin:0 0 8px;color:white;}
.hero p {font-size:15px;margin:0;opacity:.92;color:#eaf3ff!important;}
.note {color:#556579;font-size:14px;line-height:1.7;}
"""


def predict(a, b, include_qwen):
    a, b = "".join((a or "").split()), "".join((b or "").split())
    if not a or not b:
        raise gr.Error("请分别输入两条问句。")
    if len(a) > 300 or len(b) > 300:
        raise gr.Error("每条问句请控制在 300 字以内。")
    rows = []
    for key, label in METHODS:
        if key == "qwen" and not include_qwen:
            continue
        try:
            start = time.perf_counter()
            values, threshold = infer(key, [(a, b, None)])
            value = float(values[0])
            result = "相同意图" if value >= threshold else "不同意图"
            rows.append(
                [
                    label,
                    result,
                    f"{value:.4f}",
                    f"{threshold:.4f}",
                    f"{time.perf_counter() - start:.2f} 秒",
                ]
            )
        except Exception as exc:  # noqa: BLE001 - show per-model failure in the UI
            rows.append([label, "运行失败", "—", "—", str(exc)[:80]])
    successful = [r for r in rows if r[1] in ("相同意图", "不同意图")]
    same = sum(r[1] == "相同意图" for r in successful)
    summary = f"### 比较完成\n{len(successful)} 种方法成功运行，其中 **{same} 种判断为相同意图**，**{len(successful) - same} 种判断为不同意图**。各方法的分数含义和尺度不同，请看各自阈值。"
    if len(successful) != len(rows):
        summary += "\n\n部分方法运行失败，请查看表格最后一列。"
    return summary, rows


def build_demo():
    with gr.Blocks(title="中文短文本语义匹配") as demo:
        gr.HTML(
            '<div class="hero"><h1>中文短文本语义匹配</h1><p>输入两条金融问句，比较五种方法对询问意图的判断</p></div>'
        )
        with gr.Row():
            a = gr.Textbox(
                label="问句甲", placeholder="例如：借呗怎么提前还款？", lines=2
            )
            b = gr.Textbox(
                label="问句乙", placeholder="例如：如何提前还借呗？", lines=2
            )
        with gr.Row():
            include = gr.Checkbox(
                label="同时运行 Qwen3-4B（首次加载会稍慢）", value=True
            )
            button = gr.Button("开始比较", variant="primary")
        summary = gr.Markdown("输入问句后点击“开始比较”。")
        table = gr.Dataframe(
            headers=["方法", "判断", "模型分数", "判定阈值", "本次耗时或错误"],
            datatype=["str"] * 5,
            interactive=False,
            wrap=True,
            label="各方法结果",
        )
        gr.Examples(
            examples=[
                ["借呗怎么提前还款", "如何提前还借呗"],
                ["借呗能提前还款吗", "借呗怎么申请延期还款"],
                ["花呗怎么提升额度", "花呗额度如何提高"],
            ],
            inputs=[a, b],
            label="点击示例填入问句",
        )
        gr.HTML(
            '<p class="note">这是课程实验原型。分类阈值来自验证集；页面仅展示模型预测，不保证金融业务答案准确。模型权重需按 README 下载到本机。</p>'
        )
        button.click(predict, [a, b, include], [summary, table], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    if not Path("models/siamese.pt").exists():
        raise SystemExit("缺少训练权重，请先按 README 完成训练。")
    build_demo().launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        share=False,
        css=CSS,
        theme=gr.themes.Soft(primary_hue="blue"),
    )
