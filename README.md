# 基于多层次语义表示与大语言模型的中文短文本匹配研究

自然语言理解课程设计第 8 题。输入两个金融问句，判断用户意图是否相同。1 表示相同，0 表示不同。重点研究词面重合度对误判的影响。

## 本地运行

在项目根目录使用 Apple Silicon Mac、Python 3.10、uv。脚本可重复运行。重新训练会覆盖同名权重和验证结果。

```bash
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt
bash fetch.sh
python corpus.py
bash fetch.sh bert
python experiment.py tfidf siamese bert
python svm_exp.py
python compare.py --pair '如何注销银行卡' '银行卡怎么取消'
python audit.py
```

已有权重时直接运行 compare.py 即可。用 --methods tfidf 可单独运行统计方法。TF-IDF 输出余弦相似度，神经网络输出正类 softmax 分值，分数不可跨模型直接比较。

## 网页界面

在项目根目录安装界面依赖并启动本地页面。界面默认运行五种方法，勾选框可关闭 Qwen 以缩短等待。页面只在本机 `127.0.0.1:7860` 监听，不提供公网共享。已在 Edge 中验证输入、示例填充和五种模型结果表。

```bash
source .venv/bin/activate
uv pip install -r requirements-llm.txt
uv pip install -r requirements-ui.txt
python app.py
```

也可双击 `启动网页界面.command`，它会等待服务器就绪后用 Edge 打开页面。请先按照下文完成数据准备与模型训练。模型权重保持在本机 `models/`，未上传到仓库。

## 数据与公平性

使用 [CLUE 的 AFQMC](https://github.com/CLUEbenchmark/CLUE#1-afqmc-蚂蚁金融语义相似度-ant-financial--question-matching-corpus)，由 fetch.sh 下载官方压缩包并校验 SHA-256。公开下载包没有单独的许可文件，仅用于本地课程实验，不随仓库分发。提交前需再核实使用条款。模型同样仅提供下载脚本。

- 去除空白，按交换顺序后仍视作同一对的规则去重，优先保留训练集首次出现的记录。训练集删除 2 对重复，无标签冲突。单个问句仍可能在不同集合中与其他问句组合。
- 官方 test 缺少标签。按随机种子 2026 分层划分官方 train，训练 31,332 对（正例 9,649），验证 3,000 对（正例 924）。从官方 dev 分层抽 500 对（正例 155）作为课程独立测试集，控制本地大模型推理成本。不可与官方榜单直接比较。
- 所有连续分数在验证集选正类 F1 最大的阈值，分数达到阈值即预测相同。神经模型按验证 F1 选轮次。混淆矩阵行是真值、列是预测，顺序为 0、1。记录 Accuracy、Precision、Recall、F1。验证结果有选择偏差，不能作为最终泛化成绩。
- audit.py 只读训练和验证数据。用字符集合 Jaccard ≥ 0.5 定义高重合负例，< 0.25 定义低重合正例。误判明细留在本机 data 目录，汇总见 results。两组是探索性分析。

## 五种方法

1. 字符 TF-IDF 取一元和二元片段，最小文档频数 2，只用训练问句拟合词表和 IDF。
2. TF-IDF 差异和乘积特征 + 线性 SVM。
3. 共享权重的 Siamese-BiLSTM。每问最多 32 字，双向编码后掩码最大池化，拼接绝对差与逐元素乘积进行分类。学习率 0.003。
4. [UER 中文 RoBERTa 两层版](https://huggingface.co/uer/chinese_roberta_L-2_H-128) 使用 BERT 句对分类架构，最多 64 个 token，学习率 0.00005。两个训练模型均用 AdamW、批量 128、3 轮，优先 MPS。不同设备与算子可能带来数值差异。
5. [Qwen3-4B MLX 4bit](https://huggingface.co/mlx-community/Qwen3-4B-4bit) 零样本、关闭思考、贪心解码、至多 1 个新 token，并把候选 token 限定为 0 或 1。完整模板在 compare.py。只接受 0 或 1，保存推理进度，异常输出中止并提示。预训练可能接触公开语料，报告需讨论污染风险。

### 已完成的独立测试

测试集 500 对，阈值由验证集固定后一次性评估。Qwen 使用零样本约束解码完成 500 对推理，耗时 103.54 秒（含模型加载）。Qwen 本地推理环境为 MLX-LM 0.29.1 与 MLX 0.32.5。

| 方法 | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| TF-IDF | 44.60% | 34.67% | 89.03% | 49.91% |
| TF-IDF + SVM | 51.20% | 36.95% | 81.29% | 50.81% |
| Siamese-BiLSTM | 60.20% | 42.36% | 78.71% | 55.08% |
| 两层中文 RoBERTa | 42.20% | 32.55% | 80.65% | 46.38% |
| Qwen3-4B 零样本 | 73.40% | 61.00% | 39.35% | 47.84% |

这些阈值优化正类 F1，准确率普遍较低。不要只看一个指标。365 对高字符重合负例中，TF-IDF、双向 LSTM、轻量 RoBERTa 分别误报 356、282、286 对。轻量预训练模型表现不理想，本项目不将其解释为所有 BERT 模型的表现。

### 大模型与最终评测

先验证本地模型能输出合规标签。下列最后一条仅在所有方法和阈值固定后执行。运行耗时包含模型加载与预处理。

```bash
uv pip install -r requirements-llm.txt
bash fetch.sh qwen
python compare.py --pair '怎么还款' '如何办理还款' --methods qwen
python compare.py --final --methods tfidf svm siamese bert qwen
```

最终结果写入 results/final.json。网页界面包含实时推理、独立测试指标、真实典型案例和方法说明，可按 `视频演示提纲.md` 录制 3～5 分钟的真实操作视频。先前由静态画面拼成的视频不符合演示要求，已经移除。仓库忽略数据、权重和虚拟环境。报告应注明 AI 辅助方案设计、编程和调试的范围，并记录本人实际核查的样本、代码和复现实验。

## 技术报告与论文语料

[技术报告 PDF](report/技术报告.pdf) 和 [可编辑 Markdown](report/技术报告.md) 按实际测试结果编写。报告中的高重合负例和自助采样统计可运行 `python scripts/analyze_test.py` 复现。PDF 可先安装 `report/requirements-report.txt`，再运行 `python report/build_pdf.py` 重建。

四篇论文的原始 PDF、逐页提取文本、DeepSeek API 全文中文译文、页码对应与术语表保存在本机 `论文语料/`。该目录不上传到公开仓库。`scripts/prepare_papers.py` 可下载并提取原文，`scripts/translate_papers.py` 在配置 DeepSeek API 密钥后会跳过已完成片段，继续未完成翻译。报告以原文论文和本机实验文件核查事实与数字。
