"""Architecture diagram of the Person 1 response-level classifier (for the Methodology section).

Usage (from the repository root; needs only matplotlib)::

    python -m src.person1_riahana.architecture

Writes ``report/figures/person1/architecture.pdf`` and ``.png``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, INK_2 = "#0b0b0b", "#52514e"
FONT_SCALE = 1.2  # larger labels so the diagram stays readable at page width
FROZEN_FILL, FROZEN_EDGE = "#ecebe8", "#8d8c87"   # pretrained encoder (fine-tuned)
TRAIN_FILL, TRAIN_EDGE = "#fbe1d6", "#eb6834"     # new head, trained from scratch
DATA_FILL, DATA_EDGE = "#dceafa", "#2a78d6"       # data / prediction


class ArchitectureDiagram:
    """Input pair -> RoBERTa / DeBERTa-v3 encoder -> [CLS] head -> decision, plus the shortcut tests."""

    def __init__(self, width: float = 7.6, height: float = 5.0):
        self.fig, self.ax = plt.subplots(figsize=(width, height))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")

    def box(self, x, y, w, h, text="", fill=FROZEN_FILL, edge=FROZEN_EDGE, size=8.5, weight="normal",
            ls="-", lw=1.2, align="center"):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                         facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls))
        if text:
            tx = x + w / 2 if align == "center" else x + 0.1
            self.ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size * FONT_SCALE, color=INK,
                         weight=weight, linespacing=1.3)

    def arrow(self, x0, y0, x1, y1, text=None, dx=0.06):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                          color=INK_2, linewidth=1.2, shrinkA=0, shrinkB=0))
        if text:
            self.ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, text, ha="left", va="center", fontsize=7.5 * FONT_SCALE, color=INK_2)

    def label(self, x, y, text, size=8, color=INK_2, ha="center", weight="normal", style="normal"):
        self.ax.text(x, y, text, ha=ha, va="center", fontsize=size * FONT_SCALE, color=color, weight=weight, style=style)

    def draw(self):
        top = 4.78
        # 1. input pair
        x, w = 0.1, 1.75
        self.label(x + w / 2, top, "1. Input pair", size=9.5, color=INK, weight="bold")
        self.box(x, 3.05, w, 1.1, "Context:\nknowledge passage\n+ question\n(cut first if too long)",
                 fill=DATA_FILL, edge=DATA_EDGE, size=8)
        self.box(x, 2.15, w, 0.7, "Response\n(never cut)", fill=DATA_FILL, edge=DATA_EDGE, size=8)
        self.label(x + w / 2, 1.82, "[CLS] context [SEP]\nresponse [SEP]  ≤ 384 tokens", size=7.2)

        # 2. encoder
        x, w = 2.2, 2.6
        self.label(x + w / 2, top, "2. Encoder (RoBERTa / DeBERTa-v3)", size=9.5, color=INK, weight="bold")
        self.box(x, 1.45, w, 3.1, fill="#fcfcfb", edge=FROZEN_EDGE, ls="--", lw=1.0)
        self.label(x + w - 0.08, 4.4, "pretrained · fully fine-tuned", size=7.2, ha="right", style="italic")
        self.box(x + 0.15, 1.6, w - 0.3, 0.42, "Token + position embeddings", size=8)
        lx, ly, lw_, lh = x + 0.15, 2.2, w - 0.3, 1.55
        self.box(lx, ly, lw_, lh, fill="#f6f5f3", edge=FROZEN_EDGE, lw=1.0)
        self.label(lx + lw_ - 0.08, ly + lh - 0.15, "× 12 layers", size=8, ha="right", color=INK, weight="bold")
        self.box(lx + 0.12, ly + 0.72, lw_ - 0.24, 0.5, "Bidirectional self-attention\n(12 heads, hidden 768)", size=7.6)
        self.box(lx + 0.12, ly + 0.12, lw_ - 0.24, 0.45, "Feed-forward + residual", size=7.6)
        self.box(x + 0.15, 3.88, w - 0.3, 0.33, "Final vector of [CLS]", size=8)
        cx = x + w / 2
        self.arrow(cx, 2.02, cx, 2.2)
        self.arrow(cx, 3.75, cx, 3.88)
        self.label(x + w / 2, 1.12, "RoBERTa: absolute positions, 50k BPE\n"
                                    "DeBERTa-v3: disentangled relative attention, 128k vocab", size=7.0)

        # 3. classification head
        x, w = 5.1, 1.2
        self.label(x + w / 2 + 0.05, top, "3. Head", size=9.5, color=INK, weight="bold")
        self.box(x, 3.35, w, 0.7, "Dense + dropout\n(new, trained)", fill=TRAIN_FILL, edge=TRAIN_EDGE, size=8, weight="bold")
        self.box(x, 2.45, w, 0.55, "Linear → 2 logits", fill=TRAIN_FILL, edge=TRAIN_EDGE, size=8)
        self.box(x, 1.55, w, 0.6, "softmax\n→ P(hallucinated)", fill=DATA_FILL, edge=DATA_EDGE, size=8)
        self.arrow(x + w / 2, 3.35, x + w / 2, 3.0)
        self.arrow(x + w / 2, 2.45, x + w / 2, 2.15)

        # 4. decision
        x, w = 6.55, 1.0
        self.label(x + w / 2, top, "4. Decision", size=9.5, color=INK, weight="bold")
        self.box(x, 3.4, w, 0.55, "Hallucinated", fill=DATA_FILL, edge=DATA_EDGE, size=8, weight="bold")
        self.box(x, 2.5, w, 0.55, "P ≥ 0.5 ?", size=8.5)
        self.box(x, 1.6, w, 0.55, "Grounded", fill=DATA_FILL, edge=DATA_EDGE, size=8, weight="bold")
        self.arrow(x + w / 2, 3.05, x + w / 2, 3.4, text="yes")
        self.arrow(x + w / 2, 2.5, x + w / 2, 2.15, text="no")

        # connections between columns
        self.arrow(1.85, 3.0, 2.2, 3.0)
        self.arrow(4.65, 4.05, 5.1, 3.75)
        self.arrow(6.3, 1.85, 6.55, 2.6)

        # shortcut tests and legend
        self.box(0.1, 0.08, 4.7, 0.62, "", fill="#fffaf7", edge=TRAIN_EDGE, lw=1.0)
        self.ax.text(0.2, 0.52, "Shortcut tests on the same pipeline:", fontsize=8 * FONT_SCALE, color=INK, weight="bold", va="center")
        self.ax.text(0.2, 0.25, "no context · wrong context · other dataset · length / overlap baselines",
                     fontsize=7.2 * FONT_SCALE, color=INK, va="center")
        for i, (fill, edge, text) in enumerate([(FROZEN_FILL, FROZEN_EDGE, "pretrained, fine-tuned"),
                                                (TRAIN_FILL, TRAIN_EDGE, "new head (from scratch)"),
                                                (DATA_FILL, DATA_EDGE, "data / prediction")]):
            yy = 0.62 - i * 0.22
            self.box(5.05, yy - 0.07, 0.24, 0.14, fill=fill, edge=edge, lw=1.0)
            self.label(5.38, yy, text, size=7.2, ha="left")
        return self.fig

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig = self.draw()
        fig.tight_layout(pad=0.15)
        fig.savefig(out_dir / "architecture.pdf")
        fig.savefig(out_dir / "architecture.png", dpi=250)
        plt.close(fig)
        print(f"Wrote {out_dir / 'architecture.pdf'} and .png")


if __name__ == "__main__":
    ArchitectureDiagram().save(Path("report/figures/person1"))
