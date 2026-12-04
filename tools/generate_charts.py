"""Generate the SVG charts used in README.md / README.zh-CN.md / README.en.md.

Pure standard library, no dependencies. Run: python tools/generate_charts.py
"""

from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets" / "charts"
OUT.mkdir(parents=True, exist_ok=True)
CURRENT_DIR = OUT

TEXT = "#1f2328"
MUTED = "#57606a"
GRID = "#d8dee4"
BG = "#ffffff"
BLUE = "#0969da"
GREEN = "#1a7f37"
RED = "#cf222e"
ORANGE = "#bf8700"
PURPLE = "#8250df"
GREY = "#8c959f"
CHIP = "#f0f3f6"
HEADROOM = "#daf0e2"
CALLOUT = "#eaf6ee"
WARN = "#fff4e6"
ONCOLOR = "#ffffff"


def set_theme(dark=False):
    """Switch module-level colors between GitHub light and dark palettes."""
    global TEXT, MUTED, GRID, BG, BLUE, GREEN, RED, ORANGE, PURPLE, GREY
    global CHIP, HEADROOM, CALLOUT, WARN, ONCOLOR
    if dark:
        TEXT, MUTED, GRID, BG = "#e6edf3", "#8b949e", "#30363d", "#0d1117"
        BLUE, GREEN, RED = "#58a6ff", "#3fb950", "#f85149"
        ORANGE, PURPLE, GREY = "#d29922", "#bc8cff", "#6e7681"
        CHIP, HEADROOM, CALLOUT, WARN = "#21262d", "#163827", "#12261a", "#302410"
        ONCOLOR = "#ffffff"
    else:
        TEXT, MUTED, GRID, BG = "#1f2328", "#57606a", "#d8dee4", "#ffffff"
        BLUE, GREEN, RED = "#0969da", "#1a7f37", "#cf222e"
        ORANGE, PURPLE, GREY = "#bf8700", "#8250df", "#8c959f"
        CHIP, HEADROOM, CALLOUT, WARN = "#f0f3f6", "#daf0e2", "#eaf6ee", "#fff4e6"
        ONCOLOR = "#ffffff"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def head(w=860, h=420, title=""):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">'
        f'<rect width="{w}" height="{h}" fill="{BG}"/>'
        f'<text x="24" y="34" font-family="system-ui,-apple-system,Segoe UI,sans-serif" '
        f'font-size="19" font-weight="700" fill="{TEXT}">{esc(title)}</text>'
    )


def txt(x, y, s, size=13, fill=TEXT, anchor="start", weight="400", family="system-ui,-apple-system,Segoe UI,sans-serif"):
    return (f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>')


def rect(x, y, w, h, fill, rx=4, stroke=None, sw=1):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st}/>'


def line(x1, y1, x2, y2, color=GRID, sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}/>'


def save(name, parts):
    CURRENT_DIR.mkdir(parents=True, exist_ok=True)
    (CURRENT_DIR / name).write_text("\n".join(parts) + "\n</svg>\n", encoding="utf-8")
    print("wrote", CURRENT_DIR.name + "/" + name)


# 1. Prefill scaling ---------------------------------------------------------
def prefill_chart():
    w, h = 860, 390
    x0, y0, x1, y1 = 90, 300, 810, 80
    p = [head(w, h, "Prompt processing throughput — Qwen4 UD-IQ4_XS on RTX 5090 Laptop 24GB")]
    vals = [("2K", 3390.8, 2127), ("8K", 4032.7, 8275), ("16K", 4008.7, 16438), ("30K", 3765.7, 30059)]
    for v in (0, 1000, 2000, 3000, 4000, 4500):
        yy = y0 - (v / 4500) * (y0 - y1)
        p.append(line(x0, yy, x1, yy, GRID, 1))
        p.append(txt(x0 - 12, yy + 4, f"{v}", 12, MUTED, "end"))
    p.append(txt(24, (y0 + y1) / 2, "tokens/s", 13, MUTED, "middle"))
    points = []
    for i, (label, v, toks) in enumerate(vals):
        xx = x0 + 70 + i * 210
        yy = y0 - (v / 4500) * (y0 - y1)
        points.append((xx, yy))
        p.append(txt(xx, y0 + 26, f"{label}\n({toks:,} tok)".replace("\n", " "), 12, TEXT, "middle"))
        p.append(f'<circle cx="{xx}" cy="{yy}" r="6" fill="{BLUE}" stroke="#fff" stroke-width="2"/>')
        p.append(txt(xx, yy - 14, f"{v:,.0f}", 13, BLUE, "middle", "700"))
    p.append('<polyline points="' + " ".join(f"{x},{y}" for x, y in points) + f'" fill="none" stroke="{BLUE}" stroke-width="3"/>')
    p.append(txt(x0, 355, "Measured with llama-server timings; each long prompt is unique (no prefix cache).", 12, MUTED))
    save("prefill-by-length.svg", p)


# 2. Decode by scenario ------------------------------------------------------
def decode_chart():
    w, h = 860, 420
    p = [head(w, h, "Decode speed by scenario — MTP enabled (draft depth 1)")]
    rows = [
        ("Short chat (warm, 31 tok)", 84.2, GREY),
        ("Code / reasoning off", 133.4, BLUE),
        ("Code / reasoning low", 148.6, BLUE),
        ("Code / reasoning high", 157.3, GREEN),
        ("Code / MTP off (reference)", 121.3, ORANGE),
    ]
    x0, top, rowh = 300, 82, 58
    for i, (label, v, color) in enumerate(rows):
        y = top + i * rowh
        p.append(txt(x0 - 14, y + 20, label, 13, TEXT, "end"))
        p.append(rect(x0, y, 470, 26, CHIP, 5))
        p.append(rect(x0, y, 470 * v / 170, 26, color, 5))
        p.append(txt(x0 + 470 * v / 170 + 10, y + 19, f"{v:.1f} tok/s", 13, color, "start", "700"))
    for v in (0, 50, 100, 150):
        x = x0 + 470 * v / 170
        p.append(line(x, top - 8, x, top + len(rows) * rowh - 12, GRID, 1))
        p.append(txt(x, top + len(rows) * rowh + 8, str(v), 11, MUTED, "middle"))
    p.append(txt(x0 + 235, h - 18, "tokens per second", 12, MUTED, "middle"))
    save("decode-by-scenario.svg", p)


# 3. Concurrency -------------------------------------------------------------
def concurrency_chart():
    w, h = 860, 400
    p = [head(w, h, "Concurrent requests — aggregate throughput vs per-request speed")]
    groups = [(1, 122.7, 139.6), (2, 146.5, 95.0), (4, 156.3, 55.3)]
    x0, y0, top = 110, 310, 90
    p.append(line(x0, y0, 800, y0, MUTED, 1.5))
    p.append(txt(70, 200, "tok/s", 12, MUTED, "middle"))
    for v in (0, 50, 100, 150):
        y = y0 - v / 170 * (y0 - top)
        p.append(line(x0, y, 800, y, GRID, 1))
        p.append(txt(x0 - 12, y + 4, str(v), 11, MUTED, "end"))
    for i, (n, agg, per) in enumerate(groups):
        cx = 190 + i * 230
        for j, (val, color, label) in enumerate([(agg, BLUE, "aggregate"), (per, ORANGE, "per request")]):
            bw = 62
            x = cx - 70 + j * 75
            bh = val / 170 * (y0 - top)
            p.append(rect(x, y0 - bh, bw, bh, color, 4))
            p.append(txt(x + bw / 2, y0 - bh - 8, f"{val:.1f}", 12, color, "middle", "700"))
        p.append(txt(cx, y0 + 24, f"{n} request{'s' if n > 1 else ''}", 13, TEXT, "middle"))
    p.append(rect(590, 70, 14, 14, BLUE, 3))
    p.append(txt(610, 82, "aggregate tok/s", 12, TEXT))
    p.append(rect(590, 92, 14, 14, ORANGE, 3))
    p.append(txt(610, 104, "per-request tok/s (avg)", 12, TEXT))
    p.append(txt(x0, 370, "Batching raises total throughput ~27% from 1 to 4 requests, but each request slows down.", 12, MUTED))
    save("concurrency.svg", p)


# 4. MTP on/off --------------------------------------------------------------
def mtp_chart():
    w, h = 860, 380
    p = [head(w, h, "MTP speculative decoding — same code task, reasoning_effort=low")]
    x0, y0, top = 180, 290, 80
    items = [("MTP on (depth 1)", 148.6, GREEN), ("MTP off", 121.3, ORANGE)]
    for v in (0, 50, 100, 150):
        y = y0 - v / 170 * (y0 - top)
        p.append(line(x0, y, 780, y, GRID, 1))
        p.append(txt(x0 - 12, y + 4, str(v), 11, MUTED, "end"))
    for i, (label, v, color) in enumerate(items):
        x = 280 + i * 300
        bh = v / 170 * (y0 - top)
        p.append(rect(x, y0 - bh, 150, bh, color, 6))
        p.append(txt(x + 75, y0 - bh - 12, f"{v:.1f} tok/s", 16, color, "middle", "700"))
        p.append(txt(x + 75, y0 + 26, label, 13, TEXT, "middle"))
    p.append(rect(560, 112, 210, 52, CALLOUT, 8, GREEN, 1))
    p.append(txt(665, 134, "+22.5% faster", 17, GREEN, "middle", "700"))
    p.append(txt(665, 154, "draft accepted 193/204 (95%)", 11, GREEN, "middle"))
    p.append(txt(x0, 350, "With --spec-type none, llama.cpp ignores the packed blk.40 MTP layer (expected warnings).", 12, MUTED))
    save("mtp-on-off.svg", p)


# 5. Quant accuracy vs VRAM --------------------------------------------------
def quant_chart():
    w, h = 860, 480
    p = [head(w, h, "Quantization trade-off — accuracy vs weights in memory (Unsloth published eval)")]
    rows = [
        ("UD-IQ1_S", 89.6, 9.8, GREY),
        ("UD-IQ2_XS", 93.8, 13.0, GREY),
        ("UD-IQ3_XXS", 94.8, 17.2, GREY),
        ("UD-IQ4_XS  ← chosen", 95.2, 20.5, GREEN),
        ("UD-Q4_K_XL", 95.0, 24.7, BLUE),
        ("UD-Q6_K", 95.3, 29.2, GREY),
        ("UD-Q8_K_XL", 94.8, 40.5, GREY),
    ]
    x0, top, rowh = 250, 78, 52
    for i, (name, acc, vram, color) in enumerate(rows):
        y = top + i * rowh
        p.append(txt(x0 - 14, y + 20, name, 13, color if color == GREEN else TEXT, "end", "700" if color == GREEN else "400"))
        p.append(rect(x0, y, 420, 24, CHIP, 5))
        p.append(rect(x0, y, 420 * (acc - 88) / 8, 24, color, 5))
        p.append(txt(x0 + 420 * (acc - 88) / 8 + 10, y + 18, f"{acc}%", 12, color, "start", "700"))
        p.append(txt(790, y + 18, f"{vram} GB", 12, MUTED, "end"))
    p.append(txt(790, 72, "weights in memory", 11, MUTED, "end"))
    p.append(txt(x0, 455, "BF16 reference = 95.3%. Engram table kept out of VRAM/RAM budget in the 'weights' column.", 12, MUTED))
    save("quant-accuracy-vram.svg", p)


# 6. Public comparison -------------------------------------------------------
def public_comparison_chart():
    w, h = 860, 440
    p = [head(w, h, "Public reference numbers vs our measurement (different hardware & methods)")]
    groups = [
        ("This run: 5090 Laptop 24GB\nIQ4_XS", 4009, 157, GREEN),
        ("Unsloth: B200\nUD-IQ4_XS", 6148, 172, BLUE),
        ("Unsloth: RTX 5090 32GB\nUD-Q4_K_XL", 7533, 167, ORANGE),
    ]
    x0, y0, top = 120, 330, 90
    for v in (0, 2000, 4000, 6000, 8000):
        y = y0 - v / 8000 * (y0 - top)
        p.append(line(x0, y, 800, y, GRID, 1))
        p.append(txt(x0 - 12, y + 4, str(v), 11, MUTED, "end"))
    p.append(txt(36, 210, "pref tok/s", 12, MUTED, "middle"))
    for i, (label, prefill, decode, color) in enumerate(groups):
        cx = 220 + i * 230
        bh = prefill / 8000 * (y0 - top)
        p.append(rect(cx - 42, y0 - bh, 84, bh, color, 5))
        p.append(txt(cx, y0 - bh - 10, f"{prefill:,}", 13, color, "middle", "700"))
        p.append(txt(cx, y0 - bh - 28, f"tg {decode}", 12, color, "middle"))
        for k, part in enumerate(label.split("\n")):
            p.append(txt(cx, y0 + 24 + k * 16, part, 12, TEXT, "middle"))
    p.append(txt(x0, 405, "Prefill: our 16K chat request vs llama-bench pp4096; decode: our reasoning_high chat vs llama-bench tg128. Not apples-to-apples.", 11, MUTED))
    save("public-benchmark-comparison.svg", p)


# 7. VRAM budget -------------------------------------------------------------
def vram_chart():
    w, h = 860, 330
    p = [head(w, h, "VRAM budget on RTX 5090 Laptop (24,463 MiB)")]
    x0, y, barw = 80, 120, 700
    used = 20960
    total = 24463
    p.append(rect(x0, y, barw, 64, CHIP, 8))
    p.append(rect(x0, y, barw * used / total, 64, BLUE, 8))
    p.append(rect(x0 + barw * used / total, y, barw * (total - used) / total, 64, HEADROOM, 8))
    p.append(txt(x0 + barw * used / 2 / total, y + 39, "20,960 MiB used (85.7%)", 15, ONCOLOR, "middle", "700"))
    p.append(txt(x0 + barw * (used + total) / 2 / total, y + 39, "3,503 MiB", 12, GREEN, "middle", "700"))
    p.append(txt(x0, y + 100, "Model weights + MTP + Q8 KV cache + compute buffers", 12, MUTED))
    p.append(rect(x0, 235, 420, 42, WARN, 8, ORANGE, 1))
    p.append(txt(x0 + 14, 262, "PLE / engram table kept in host RAM: ~11.5 GB", 13, ORANGE))
    p.append(txt(x0, 307, "63.4 GiB system RAM available; no SSD read sits on the hot path after warm-up.", 12, MUTED))
    save("vram-budget.svg", p)


# 8. Engine decision ---------------------------------------------------------
def engine_chart():
    w, h = 860, 360
    p = [head(w, h, "Engine selection — what was tested on this machine")]
    cards = [
        (40, "Strata 0.1.55", "pack built, engine rejected", "expert geometry is not whole blocks", RED),
        (315, "Basalt 0.3.3", "engine present, converter missing", "no tools/convert/convert.py in Win archive", ORANGE),
        (590, "llama.cpp b12973", "WORKS — chosen", "qwen4exp + MTP + OpenAI API", GREEN),
    ]
    for x, name, status, detail, color in cards:
        p.append(rect(x, 80, 250, 220, BG, 10, color, 2))
        p.append(rect(x, 80, 250, 42, color, 10))
        p.append(rect(x, 108, 250, 14, color, 0))
        p.append(txt(x + 125, 108, name, 15, ONCOLOR, "middle", "700"))
        p.append(txt(x + 125, 152, status, 13, color, "middle", "700"))
        for k, chunk in enumerate([detail[i:i + 30] for i in range(0, len(detail), 30)]):
            p.append(txt(x + 125, 188 + k * 22, chunk, 12, MUTED, "middle"))
    p.append(txt(40, 335, "Bundled llama.cpp b10840 (2026-09) is too old: Qwen4 landed in PR #33626 on 2026-12-03.", 12, MUTED))
    save("engine-decision.svg", p)


def generate_all():
    prefill_chart()
    decode_chart()
    concurrency_chart()
    mtp_chart()
    quant_chart()
    public_comparison_chart()
    vram_chart()
    engine_chart()


if __name__ == "__main__":
    set_theme(False)
    CURRENT_DIR = OUT
    generate_all()
    set_theme(True)
    CURRENT_DIR = OUT / "dark"
    generate_all()
