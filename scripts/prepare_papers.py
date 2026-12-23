"""Extract source papers into page-linked, resumable translation chunks."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlretrieve

import fitz

ROOT = Path("论文语料")
PAPERS = [
    (
        "01_CLUE",
        "CLUE: A Chinese Language Understanding Evaluation Benchmark",
        "https://aclanthology.org/2020.coling-main.419.pdf",
    ),
    (
        "02_Siamese_LSTM",
        "Siamese Recurrent Architectures for Learning Sentence Similarity",
        "https://cdn.aaai.org/ojs/10350/10350-13-13878-1-2-20201228.pdf",
    ),
    (
        "03_BERT",
        "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        "https://arxiv.org/pdf/1810.04805",
    ),
    ("04_Qwen3", "Qwen3 Technical Report", "https://arxiv.org/pdf/2505.09388"),
    ("05_PKU_Diff", "融合语境语义差异特征的短文本匹配模型", "https://xbna.pku.edu.cn/CN/article/downloadArticleFile.do?attachType=PDF&id=3824"),
    ("06_Question_Matching", "基于渐进机器学习的中文问句匹配方法", "https://cje.ustb.edu.cn/cn/article/pdf/preview/10.13374/j.issn2095-9389.2023.11.05.002.pdf"),
    ("07_SBERT", "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", "https://arxiv.org/pdf/1908.10084"),
]
previous = (
    json.loads((ROOT / "manifest.json").read_text())
    if (ROOT / "manifest.json").exists()
    else {}
)
previous_papers = {p["folder"]: p for p in previous.get("papers", [])}
manifest = {
    "created_at": previous.get("created_at", datetime.now(timezone.utc).isoformat()),
    "translation_model": previous.get("translation_model"),
    "papers": [],
}
for folder, title, source in PAPERS:
    directory = ROOT / folder
    pdf = directory / "original.pdf"
    if not pdf.exists():
        directory.mkdir(parents=True, exist_ok=True)
        urlretrieve(source, pdf)
    raw = pdf.read_bytes()
    document = fitz.open(stream=raw, filetype="pdf")
    extracted = []
    chunks = []
    for number, page in enumerate(document, 1):
        text = page.get_text().strip()
        if len(text) < 100:
            raise ValueError(f"Page {number} in {folder} requires OCR")
        extracted.append(f"\n\n<!-- PDF page {number} -->\n\n{text}")
        lines = text.splitlines()
        current = []
        size = 0
        part = 1
        for line in lines:
            if size + len(line) > 3500 and current:
                chunks.append(
                    {
                        "id": f"{folder}-p{number:02d}-b{part:02d}",
                        "pdf_page": number,
                        "part": part,
                        "source_text": "\n".join(current),
                        "translated_text": None,
                        "status": "pending",
                    }
                )
                current, size, part = [], 0, part + 1
            current.append(line)
            size += len(line) + 1
        if current:
            chunks.append(
                {
                    "id": f"{folder}-p{number:02d}-b{part:02d}",
                    "pdf_page": number,
                    "part": part,
                    "source_text": "\n".join(current),
                    "translated_text": None,
                    "status": "pending",
                }
            )
    (directory / "extracted.md").write_text("".join(extracted).strip() + "\n")
    alignment = directory / "alignment.jsonl"
    if not alignment.exists():
        alignment.write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in chunks)
        )
    manifest["papers"].append(
        {
            **previous_papers.get(folder, {}),
            "folder": folder,
            "title": title,
            "source_url": source,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "pages": len(document),
            "extracted_characters": sum(map(len, extracted)),
            "chunks": len(chunks),
        }
    )
for folder, paper in previous_papers.items():
    if folder not in {item[0] for item in PAPERS}:
        manifest["papers"].append(paper)
(ROOT / "manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
)
print([(x["folder"], x["pages"], x["chunks"]) for x in manifest["papers"]])
