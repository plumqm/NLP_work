"""Local, evidence-backed course demo for AFQMC sentence matching."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from html import escape
from pathlib import Path

import gradio as gr

from compare import infer

# Keep MLX's generation stream on the thread that created it.
QWEN_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen")

METHODS = [
    ("tfidf", "TF-IDF 余弦"),
    ("svm", "TF-IDF + SVM"),
    ("siamese", "Siamese-BiLSTM"),
    ("bert", "轻量中文预训练模型"),
    ("qwen", "Qwen3-4B 零样本"),
]
CASE_IDS = [
    ("同义改写 · 五种方法一致", 8),
    ("字面相近 · 业务对象不同", 37),
    ("同义问句 · 大模型漏判", 7),
]
LIVE_EXAMPLES = [
    ("身份证过期能否使用借呗", 8),
    ("借呗与花呗提额", 37),
]
CSS = """
.gradio-container {max-width: 1140px !important; margin: auto !important;}
.hero {background: linear-gradient(125deg,#153e69,#2778b8);padding:20px 28px;border-radius:16px;margin:12px 0 16px;}
.hero h1 {font-size:30px;margin:0 0 8px;color:#fff!important;}
.example-row {margin-bottom:4px;}
.note {color:#556579;font-size:14px;line-height:1.7;}
.metric-group {background:#fff;border:1px solid #dce5ee;border-radius:12px;padding:18px 20px;}
.metric-row {display:grid;grid-template-columns:180px 1fr;gap:16px;margin:13px 0;align-items:center;}
.metric-name {font-size:14px;font-weight:600;color:#243b53;}
.metric-line {display:flex;align-items:center;gap:9px;margin:5px 0;font-size:12px;color:#40546a;}
.metric-line span:first-child {min-width:50px;}
.track {height:13px;flex:1;background:#edf3f8;border-radius:7px;overflow:hidden;}
.bar {height:100%;border-radius:7px;background:#3175b8;}
.bar.f1 {background:#e78b3e;}
.metric-value {min-width:52px;text-align:right;font-weight:600;}
.confusion-panel {max-width:700px;}
.confusion-matrix {width:100%;table-layout:fixed;border-collapse:separate;border-spacing:5px;}
.confusion-matrix caption {text-align:left;font-weight:600;margin-bottom:6px;}
.confusion-matrix th, .confusion-matrix td {text-align:center;padding:10px 6px;}
.confusion-matrix th {color:var(--body-text-color);font-weight:600;}
.confusion-matrix td {border-radius:8px;color:#203344;background:#e7eff7;}
.confusion-matrix td.error-cell {color:#643919;background:#fff0df;}
.confusion-matrix td strong {display:block;font-size:1.5rem;font-variant-numeric:tabular-nums;}
.confusion-matrix td span {font-size:.83rem;}
"""


def run_models(a, b, include_qwen):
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
            pair = [(a, b, None)]
            if key == "qwen":
                values, threshold = QWEN_WORKER.submit(infer, key, pair).result()
            else:
                values, threshold = infer(key, pair)
            value = float(values[0])
            rows.append(
                [
                    label,
                    "相同意图" if value >= threshold else "不同意图",
                    f"{value:.4f}",
                    f"{threshold:.4f}",
                    f"{time.perf_counter() - start:.2f} 秒",
                ]
            )
        except Exception as exc:  # noqa: BLE001 - preserve other model outputs
            rows.append([label, "运行失败", "—", "—", str(exc)[:80]])
    success = [r for r in rows if r[1] != "运行失败"]
    same = sum(r[1] == "相同意图" for r in success)
    summary = f"### 比较完成\n{len(success)} 种方法成功运行，{same} 种判断为相同意图，{len(success) - same} 种判断为不同意图。分数尺度因方法而异，应分别对照阈值。"
    if len(success) != len(rows):
        summary += "\n\n部分方法失败，错误见表格最后一列。"
    return summary, rows


def load_results():
    data = json.loads(Path("results/final.json").read_text())
    rows = []
    html = [
        '<div class="metric-group"><strong>独立测试集表现（每根条形单独从 0 到 100%）</strong>'
    ]
    for key, label in METHODS:
        m = data[key]
        rows.append(
            [
                label,
                f"{m['accuracy']:.2%}",
                f"{m['precision']:.2%}",
                f"{m['recall']:.2%}",
                f"{m['f1']:.2%}",
            ]
        )
        html.append(
            f'<div class="metric-row"><div class="metric-name">{label}</div><div>'
        )
        for field, caption, css_class in [
            ("accuracy", "准确率", ""),
            ("f1", "正类 F1", "f1"),
        ]:
            value = m[field] * 100
            html.append(
                f'<div class="metric-line"><span>{caption}</span><div class="track"><div class="bar {css_class}" style="width:{value:.2f}%"></div></div><span class="metric-value">{value:.2f}%</span></div>'
            )
        html.append("</div></div>")
    html.append("</div>")
    return data, rows, "".join(html)


def confusion_view(name):
    key = {label: key for key, label in METHODS}[name]
    m = json.loads(Path("results/final.json").read_text())[key]
    (tn, fp), (fn, tp) = m["confusion"]
    total = tn + fp + fn + tp
    return f"""
    <div class="confusion-panel">
      <table class="confusion-matrix">
        <caption>{escape(name)} 的混淆矩阵（{total} 对）</caption>
        <thead><tr><th scope="col">真实类别 ↓ / 预测类别 →</th>
          <th scope="col">预测不同</th><th scope="col">预测相同</th></tr></thead>
        <tbody>
          <tr><th scope="row">真实不同</th>
            <td><strong>{tn}</strong><span>真负例</span></td>
            <td class="error-cell"><strong>{fp}</strong><span>误报</span></td></tr>
          <tr><th scope="row">真实相同</th>
            <td class="error-cell"><strong>{fn}</strong><span>漏报</span></td>
            <td><strong>{tp}</strong><span>真正例</span></td></tr>
        </tbody>
      </table>
      <p>准确率 {m['accuracy']:.2%} · 正类 F1 {m['f1']:.2%}</p>
    </div>
    """


def load_pair(index):
    return json.loads(Path("data/holdout.json").read_text())[index]


def case_view(choice):
    idx = dict(CASE_IDS)[choice]
    a, b, y = load_pair(idx)
    rows = []
    for key, label in METHODS:
        p = json.loads(Path(f"data/{key}_predictions.json").read_text())[idx]
        t = (
            0.5
            if key == "qwen"
            else json.loads(Path(f"results/{key}_valid.json").read_text())["threshold"]
        )
        guess = int(p >= t)
        rows.append(
            [
                label,
                "相同意图" if guess else "不同意图",
                "正确" if guess == y else "错误",
            ]
        )
    return (
        f"**问句甲**　{a}\n\n**问句乙**　{b}\n\n**数据集标签**　{'相同意图' if y else '不同意图'}",
        rows,
    )


def build_demo():
    _metrics, result_rows, bars = load_results()
    with gr.Blocks(title="中文短文本语义匹配", fill_width=True) as demo:
        gr.HTML(
            '<div class="hero"><h1>中文短文本语义匹配</h1></div>'
        )
        with gr.Tabs():
            with gr.Tab("实时演示"):
                gr.Markdown("输入两条问句，或选择一个示例。")
                with gr.Row(elem_classes="example-row"):
                    example_buttons = [
                        gr.Button(label, size="sm") for label, _ in LIVE_EXAMPLES
                    ]
                with gr.Row():
                    a = gr.Textbox(
                        label="问句甲", placeholder="例如：借呗怎么提前还款？", lines=2
                    )
                    b = gr.Textbox(
                        label="问句乙", placeholder="例如：如何提前还借呗？", lines=2
                    )
                with gr.Row():
                    include = gr.Checkbox(label="同时运行 Qwen3-4B", value=True)
                    button = gr.Button("开始比较", variant="primary")
                summary = gr.Markdown(visible=False)
                table = gr.Dataframe(
                    headers=["方法", "判断", "模型分数", "判定阈值", "本次耗时或错误"],
                    datatype=["str"] * 5,
                    interactive=False,
                    wrap=True,
                    label="各方法输出",
                    visible=False,
                )

                def clear_results():
                    return gr.update(value="", visible=False), gr.update(
                        value=[], visible=False
                    )

                def select_example(index):
                    first, second, _ = load_pair(index)
                    return first, second, *clear_results()

                def compare_live(first, second, run_qwen):
                    message, rows = run_models(first, second, run_qwen)
                    return gr.update(value=message, visible=True), gr.update(
                        value=rows, visible=True
                    )

                for example, (_, index) in zip(example_buttons, LIVE_EXAMPLES):
                    example.click(
                        partial(select_example, index),
                        outputs=[a, b, summary, table],
                        concurrency_id="live-demo",
                    )
                for field in (a, b, include):
                    field.input(
                        clear_results, outputs=[summary, table],
                        concurrency_id="live-demo", show_progress="hidden",
                    )
                button.click(
                    compare_live, [a, b, include], [summary, table],
                    concurrency_id="live-demo", concurrency_limit=1,
                )
            with gr.Tab("实验结果"):
                gr.Markdown(
                    "### 独立测试集\n五种方法使用同一批 500 对问句。监督方法的阈值在验证集确定，测试集只用于最终评价。"
                )
                gr.HTML(bars)
                gr.Dataframe(
                    value=result_rows,
                    headers=["方法", "准确率", "精确率", "召回率", "正类 F1"],
                    datatype=["str"] * 5,
                    interactive=False,
                    label="实际测试指标",
                )
                choice = gr.Dropdown(
                    choices=[label for _, label in METHODS],
                    value="Siamese-BiLSTM",
                    label="查看某方法的混淆矩阵",
                )
                detail = gr.HTML(confusion_view("Siamese-BiLSTM"))
                choice.change(confusion_view, choice, detail)
                gr.Markdown(
                    "**读图提示**　Qwen 的准确率最高，但相同意图的召回率只有 39.35%；双向 LSTM 的正类 F1 最高，为 55.08%。"
                )
            with gr.Tab("典型案例"):
                gr.Markdown(
                    "### 从独立测试集中选出的三类案例\n此处展示已保存的真实预测，用于解释错误。案例是在完成测试后挑选的，不参与阈值调整。"
                )
                case_choice = gr.Dropdown(
                    choices=[name for name, _ in CASE_IDS],
                    value=CASE_IDS[0][0],
                    label="选择案例",
                )
                initial = case_view(CASE_IDS[0][0])
                case_text = gr.Markdown(initial[0])
                case_table = gr.Dataframe(
                    headers=["方法", "判断", "是否符合数据集标签"],
                    datatype=["str"] * 3,
                    interactive=False,
                    label="五种方法在该样本上的结果",
                    value=initial[1],
                )
                case_choice.change(
                    case_view, case_choice, [case_text, case_table]
                )
                gr.Markdown(
                    "**观察重点**　高字面重合会造成误报；Qwen 较谨慎，也会漏判部分同义句。请结合标签解释，避免仅凭单个例子评价模型。"
                )
            with gr.Tab("方法与复现"):
                gr.Markdown(
                    """### 五种技术路线\n| 方法 | 核心思路 | 是否训练任务标签 |\n|---|---|---|\n| TF-IDF 余弦 | 字符片段统计与向量相似度 | 否 |\n| TF-IDF + SVM | 字符特征与线性分类器 | 是 |\n| Siamese-BiLSTM | 共享编码器学习两个句向量 | 是 |\n| 轻量中文预训练模型 | 句对编码后微调分类器 | 是 |\n| Qwen3-4B | 零样本提示、约束输出 0/1 | 否 |\n\n### 数据与评价\n训练 31,332 对，验证 3,000 对，独立测试 500 对。准确率衡量全部预测，正类 F1 综合相同意图的精确率与召回率。\n\n### 局限\n轻量预训练模型容量较小。500 对测试样本不能代表所有金融问句。单个问句可能以不同配对出现在各数据划分中。模型输出只是实验预测。"""
                )
        gr.HTML(
            '<p class="note">数据与模型文件保存在本机。页面仅在 127.0.0.1 运行，不公开分享。</p>'
        )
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
