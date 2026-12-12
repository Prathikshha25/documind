import hashlib
import re

import numpy as np


class HashEmbedder:
    """Deterministic bag-of-words embedder so tests need no model download."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for row, t in enumerate(texts):
            for tok in re.findall(r"\w+", t.lower()):
                out[row, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = np.linalg.norm(out[row])
            if n:
                out[row] /= n
        return out


class FakeLLM:
    def generate(self, question, passages):
        return f"According to the paper [1], {passages[0]['text'][:60]}"


def make_pdf(path, pages):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
