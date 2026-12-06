"""Architecture diagram of the Person 3 LLM judge (for the Methodology section).

Usage (from the repository root; needs only matplotlib)::

    python -m src.person3_zainab.figures

Writes ``report/figures/person3/architecture.pdf`` (vector, use this in LaTeX) and ``.png``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# Colours (reference data-viz palette, light mode) and text inks.
INK = "#0b0b0b"
INK_2 = "#52514e"
FONT_SCALE = 1.2  # larger labels so the diagram stays readable at page width
FROZEN_FILL, FROZEN_EDGE = "#ecebe8", "#8d8c87"  # frozen parts: neutral grey
TRAIN_FILL, TRAIN_EDGE = "#fbe1d6", "#eb6834"  # trained parts: palette slot 2 (orange)
DATA_FILL, DATA_EDGE = "#dceafa", "#2a78d6"  # data / inputs / outputs: palette slot 1 (blue)


class ArchitectureDiagram:
    """Draws the judge pipeline: prompt → 4-bit LLM with LoRA → Yes/No read-out → decision."""

    def __init__(self, width: float = 7.6, height: float = 7.5):
        self.fig, self.ax = plt.subplots(figsize=(width, height))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")

    # ---------------------------------------------------------------- helpers
    def box(self, x, y, w, h, text="", fill=FROZEN_FILL, edge=FROZEN_EDGE, size=9, weight="normal",
            ls="-", align="center", color=INK, lw=1.3):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                         facecolor=fill, edgecolor=edge, linewidth=lw, linestyle=ls))
        if text:
            tx = x + w / 2 if align == "center" else x + 0.12
            self.ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size * FONT_SCALE, color=color,
                         weight=weight, linespacing=1.35)

    def arrow(self, x0, y0, x1, y1, color=INK_2, text=None, text_dy=0.14, text_dx=0.0):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                          color=color, linewidth=1.3, shrinkA=0, shrinkB=0))
        if text:
            self.ax.text((x0 + x1) / 2 + text_dx, (y0 + y1) / 2 + text_dy, text,
                         ha="left" if text_dx else "center", va="center" if text_dx else "bottom",
                         fontsize=7.5 * FONT_SCALE, color=INK_2)

    def label(self, x, y, text, size=8, color=INK_2, ha="center", weight="normal", style="normal"):
        self.ax.text(x, y, text, ha=ha, va="center", fontsize=size * FONT_SCALE, color=color, weight=weight, style=style)

    # ------------------------------------------------------------------ parts
    def draw_prompt(self):
        x, w = 0.15, 2.55
        self.label(x + w / 2, 7.3, "1. Input prompt", size=9.5, color=INK, weight="bold")
        rows = [
            ("Context: retrieved documents\n(cut first if too long)", 6.1, 0.9),
            ("Question: …", 5.55, 0.42),
            ("Answer: LLM response\nto be checked", 4.8, 0.6),
            ("Is every claim supported…?\nVerdict (Yes or No):", 4.05, 0.6),
        ]
        for text, y, h in rows:
            self.box(x, y, w, h, text, fill=DATA_FILL, edge=DATA_EDGE, size=8, align="left")
        self.label(x + w / 2, 3.82, "≤ 1,536 tokens, left-padded", size=7.5)

    def draw_llm(self):
        x, w = 3.05, 4.4
        self.label(x + w / 2, 7.3, "2. Decoder LLM (Qwen3-1.7B / Llama-3.2-1B)", size=9.5, color=INK, weight="bold")
        self.box(x, 3.7, w, 3.35, fill="#fcfcfb", edge=FROZEN_EDGE, ls="--", lw=1.0)
        self.label(x + w - 0.1, 6.9, "4-bit NF4 weights", size=7.5, ha="right", style="italic")
        # data flows downward: embeddings (top) -> L layers -> LM head (bottom)
        self.box(x + 0.3, 6.33, w - 0.6, 0.4, "Token embeddings (frozen)", size=8)
        self.box(x + 0.3, 3.82, w - 0.6, 0.4, "LM head → next-token scores (frozen)", size=8)
        lx, ly, lwid, lh = x + 0.3, 4.4, w - 0.6, 1.75
        self.box(lx, ly, lwid, lh, fill="#f6f5f3", edge=FROZEN_EDGE, lw=1.0)
        self.label(lx + lwid - 0.1, ly + lh - 0.15, "× L layers", size=8, ha="right", color=INK, weight="bold")
        self.box(lx + 0.15, ly + 0.9, 2.6, 0.6, "RMSNorm → causal self-attention\n(GQA, RoPE) — q, k, v, o", size=7.5)
        self.box(lx + 0.15, ly + 0.1, 2.6, 0.6, "RMSNorm → SwiGLU MLP\ngate, up, down", size=7.5)
        for yy in (ly + 0.9, ly + 0.1):
            self.box(lx + 2.9, yy + 0.07, 0.8, 0.46, "+ LoRA", fill=TRAIN_FILL, edge=TRAIN_EDGE, size=8, weight="bold")
        cx = lx + 1.45
        self.arrow(cx, 6.33, cx, ly + lh)
        self.arrow(cx, ly + 0.9, cx, ly + 0.7)
        self.arrow(cx, ly + 0.1, cx, 4.22)

    def draw_readout(self):
        y, h = 2.15, 0.8
        self.label(2.8, 3.2, "3. Verbaliser read-out", size=9.5, color=INK, weight="bold")
        self.box(0.15, y, 1.45, h, "scores at the\nlast position", size=8)
        self.box(1.95, y, 1.45, h, "keep only\n\" Yes\"   \" No\"", fill=DATA_FILL, edge=DATA_EDGE, size=8.5)
        self.box(3.75, y, 1.75, h, "softmax over 2\n→ P(hallucinated)", fill=DATA_FILL, edge=DATA_EDGE, size=8.5)
        self.arrow(1.6, y + h / 2, 1.95, y + h / 2)
        self.arrow(3.4, y + h / 2, 3.75, y + h / 2)

    def draw_decision(self):
        self.label(6.7, 3.2, "4. Decision", size=9.5, color=INK, weight="bold")
        self.box(5.95, 2.15, 1.5, 0.8, "P ≥ τ ?\n(τ tuned on\nvalidation)", size=8)
        self.box(4.75, 1.0, 1.4, 0.5, "Hallucinated", fill=DATA_FILL, edge=DATA_EDGE, size=8.5, weight="bold")
        self.box(6.35, 1.0, 1.1, 0.5, "Supported", fill=DATA_FILL, edge=DATA_EDGE, size=8.5, weight="bold")
        self.arrow(6.3, 2.15, 5.6, 1.5, text="yes", text_dy=0.0, text_dx=-0.42)
        self.arrow(7.05, 2.15, 6.95, 1.5, text="no", text_dy=0.0, text_dx=0.08)
        self.arrow(5.5, 2.55, 5.95, 2.55)

    def draw_connections(self):
        self.arrow(2.7, 6.53, 3.05, 6.53)  # prompt -> embeddings
        # LM head (bottom of the LLM) -> first read-out box, as an elbow
        self.ax.plot([5.25, 5.25, 0.88], [3.82, 3.5, 3.5], color=INK_2, linewidth=1.3)
        self.arrow(0.88, 3.5, 0.88, 2.95)

    def draw_lora_and_legend(self):
        y = 1.0
        self.box(0.15, y, 4.4, 0.72, "", fill="#fffaf7", edge=TRAIN_EDGE, lw=1.0)
        self.ax.text(0.27, y + 0.48, "LoRA on every projection W:", fontsize=8 * FONT_SCALE, color=INK, weight="bold", va="center")
        self.ax.text(0.27, y + 0.2, "h = W x + (α / r) · B A x;   W frozen,  A and B trained,  r = 16",
                     fontsize=7.8 * FONT_SCALE, color=INK, va="center")
        lx = 2.75
        for i, (fill, edge, text) in enumerate([(FROZEN_FILL, FROZEN_EDGE, "frozen (not trained)"),
                                                (TRAIN_FILL, TRAIN_EDGE, "trained (< 2% of parameters)"),
                                                (DATA_FILL, DATA_EDGE, "data / prediction")]):
            yy = 0.68 - i * 0.26
            self.box(lx, yy - 0.08, 0.28, 0.16, fill=fill, edge=edge, lw=1.0)
            self.label(lx + 0.38, yy, text, size=7.5, ha="left")
        self.label(0.15, 0.42, "Loss (training): class-weighted\ncross-entropy over {Yes, No}", size=7.5, ha="left")

    def draw(self):
        self.draw_prompt()
        self.draw_llm()
        self.draw_readout()
        self.draw_decision()
        self.draw_connections()
        self.draw_lora_and_legend()
        return self.fig

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig = self.draw()
        fig.tight_layout(pad=0.2)
        fig.savefig(out_dir / "architecture.pdf")
        fig.savefig(out_dir / "architecture.png", dpi=250)
        plt.close(fig)
        print(f"Wrote {out_dir / 'architecture.pdf'} and .png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw the Person 3 architecture diagram.")
    parser.add_argument("--out-dir", default="report/figures/person3")
    ArchitectureDiagram().save(Path(parser.parse_args().out_dir))


if __name__ == "__main__":
    main()
