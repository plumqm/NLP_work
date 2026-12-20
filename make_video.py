"""Create a screen-style walkthrough from actual CLI outputs and final metrics."""

import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

F = "/System/Library/Fonts/Hiragino Sans GB.ttc"
font = ImageFont.truetype(F, 30)
small = ImageFont.truetype(F, 23)
big = ImageFont.truetype(F, 42)
results = json.loads(Path("results/final.json").read_text())
cmds = [
    ("如何注销银行卡", "银行卡怎么取消"),
    ("借呗能提前还款吗", "借呗怎么申请延期还款"),
]
slides = [
    (
        "研究任务",
        [
            "AFQMC 中文金融问句匹配",
            "输入两个问句，判断询问意图是否相同",
            "1 表示相同，0 表示不同",
        ],
    ),
    ("数据划分", ["训练 31,332 对", "验证 3,000 对", "独立测试 500 对，正类 155 对"]),
]
for a, b in cmds:
    output = (
        subprocess.run(
            [
                ".venv/bin/python",
                "compare.py",
                "--pair",
                a,
                b,
                "--methods",
                "tfidf",
                "svm",
                "siamese",
                "bert",
                "qwen",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    slides.append(("命令行系统演示", [f"问句甲  {a}", f"问句乙  {b}", ""] + output))
slides.append(
    (
        "独立测试结果",
        ["方法      Accuracy      F1"]
        + [
            f"{n:10} {m['accuracy']:.1%}       {m['f1']:.1%}"
            for n, m in results.items()
        ],
    )
)
slides.append(
    (
        "结论与局限",
        [
            "双向 LSTM 在本次实验中取得最高正类 F1",
            "词面相近但意图不同的问句容易误报",
            "测试集只有 500 对，需谨慎解释差异",
            "模型权重与原始数据不随仓库发布",
        ],
    )
)
slide_secs = [25, 25, 35, 35, 35, 25]
assert len(slides) == len(slide_secs)
writer = imageio_ffmpeg.write_frames(
    "results/系统演示.mp4",
    (1280, 720),
    fps=8,
    codec="libx264",
    pix_fmt_in="rgb24",
    output_params=["-crf", "23", "-movflags", "+faststart"],
)
writer.send(None)
for (title, lines), seconds in zip(slides, slide_secs):
    im = Image.new("RGB", (1280, 720), "#f8fbff")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1280, 96), fill="#174a7e")
    d.text((55, 20), title, font=big, fill="white")
    y = 142
    for line in lines:
        if line:
            d.text(
                (70, y), line, font=small if len(line) > 35 else font, fill="#162c45"
            )
        y += 58
    d.text(
        (70, 668),
        "中文短文本匹配课程设计 · 根据实际程序输出生成",
        font=small,
        fill="#607080",
    )
    for _ in range(seconds * 8):
        writer.send(im.tobytes())
writer.close()
print("视频已生成，时长", sum(slide_secs), "秒")
