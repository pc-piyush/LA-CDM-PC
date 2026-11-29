"""Hand-built SVG diagrams for the talk (UF colors). Run: python make_diagrams.py -> figs/*.svg"""
from pathlib import Path

OUT = Path(__file__).parent / "figs"
BLUE, ORANGE, DARK, GRAY, LIGHT, INK, MUTED = "#0021A5", "#FA4616", "#002657", "#A7A9AC", "#F1F2F4", "#1F2A44", "#5B6475"
FONT = "font-family='Helvetica Neue, Arial, sans-serif'"


class S:
    def __init__(self, w, h):
        self.w, self.h, self.p = w, h, []

    def box(self, x, y, w, h, text, fill=LIGHT, stroke=None, color=INK, size=17, bold=False, r=12, dash=False, sub=None):
        st = stroke or fill
        d = " stroke-dasharray='6 5'" if dash else ""
        self.p.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='{r}' fill='{fill}' stroke='{st}' stroke-width='2'{d}/>")
        lines = text.split("\n")
        n = len(lines) + (1 if sub else 0)
        lh = size * 1.25
        y0 = y + h / 2 - (n - 1) * lh / 2
        for i, t in enumerate(lines):
            self.text(x + w / 2, y0 + i * lh, t, size=size, color=color, bold=bold)
        if sub:
            self.text(x + w / 2, y0 + len(lines) * lh, sub, size=size - 3, color=color if color != INK else MUTED, italic=True)

    def text(self, x, y, t, size=16, color=INK, bold=False, anchor="middle", italic=False):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        fw = " font-weight='700'" if bold else ""
        fs = " font-style='italic'" if italic else ""
        size = round(size * 1.12, 1)
        self.p.append(f"<text x='{x}' y='{y}' {FONT} font-size='{size}' fill='{color}' text-anchor='{anchor}' "
                      f"dominant-baseline='middle'{fw}{fs}>{t}</text>")

    def arrow(self, pts, color=INK, w=2.2, dash=False, label=None, lpos=None, lsize=14, lcolor=None):
        d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
        da = " stroke-dasharray='7 5'" if dash else ""
        mid = f"m{abs(hash(color)) % 10000}"
        self.p.append(f"<defs><marker id='{mid}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
                      f"orient='auto-start-reverse'><path d='M0,0 L10,5 L0,10 z' fill='{color}'/></marker></defs>")
        self.p.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{w}'{da} marker-end='url(#{mid})'/>")
        if label:
            lx, ly = lpos
            self.p.append(f"<rect x='{lx - len(label) * lsize * 0.29}' y='{ly - lsize * 0.75}' width='{len(label) * lsize * 0.58}' "
                          f"height='{lsize * 1.5}' fill='white' rx='4'/>")
            self.text(lx, ly, label, size=lsize, color=lcolor or color)

    def raw(self, s):
        self.p.append(s)

    def save(self, name):
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {self.w} {self.h}' width='{self.w}' height='{self.h}'>"
               + "".join(self.p) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg)


def clinician_loop():
    s = S(900, 330)
    s.box(20, 125, 150, 80, "Patient\nhistory", fill="#E8ECF8", color=DARK, bold=True)
    s.box(250, 30, 170, 80, "Form a\nhypothesis", fill=BLUE, color="white", bold=True)
    s.box(500, 125, 170, 80, "Order the\nmost useful test", fill=ORANGE, color="white", bold=True)
    s.box(250, 220, 170, 80, "Read the\nresult", fill="#E8ECF8", color=DARK, bold=True)
    s.box(740, 125, 140, 80, "Diagnose", fill=DARK, color="white", bold=True)
    s.arrow([(170, 150), (250, 85)])
    s.arrow([(420, 75), (520, 125)])
    s.arrow([(520, 205), (420, 255)])
    s.arrow([(300, 220), (300, 110)], label="update", lpos=(300, 165))
    s.arrow([(670, 165), (740, 165)], label="confident?", lpos=(705, 135), lsize=13)
    s.save("clinician_loop")


def lacdm_arch():
    s = S(980, 420)
    s.raw(f"<rect x='300' y='20' width='420' height='380' rx='22' fill='none' stroke='{GRAY}' stroke-width='2' stroke-dasharray='8 6'/>")
    s.text(510, 45, "ONE LLM + ONE shared LoRA adapter", size=15, color=MUTED, bold=True)
    s.box(20, 160, 200, 90, "Patient state\nhistory + results", fill="#E8ECF8", color=DARK, bold=True)
    s.box(320, 80, 380, 110, "Hypothesis agent (HA)", fill=ORANGE, color="white", bold=True, size=18,
          sub="“Hypothesis: cholecystitis, Confidence: 7/10”")
    s.box(320, 250, 380, 110, "Decision agent (DA)", fill=BLUE, color="white", bold=True, size=18,
          sub="request a test  OR  give final diagnosis")
    s.box(790, 170, 170, 70, "Environment\n(MIMIC-CDM)", fill=LIGHT, bold=True)
    s.arrow([(220, 190), (340, 135)])
    s.arrow([(220, 220), (340, 300)])
    s.arrow([(510, 190), (510, 250)])
    s.arrow([(680, 300), (790, 220)], label="test", lpos=(745, 280))
    s.arrow([(875, 170), (875, 20), (120, 20), (120, 160)], color=MUTED, label="result appended", lpos=(560, 20), lcolor=MUTED)
    s.save("lacdm_arch")


def cycle():
    s = S(900, 330)
    items = [(80, "1 · Decision agent", "GRPO · reward = correct dx\n+ format − test cost", BLUE),
             (350, "2 · Hypothesis agent", "SFT on true disease", ORANGE),
             (620, "3 · Confidence", "GRPO · log-score\ncalibration reward", DARK)]
    for x, t, sub, c in items:
        s.box(x, 60, 220, 70, t, fill=c, color="white", bold=True, size=18)
        for i, line in enumerate(sub.split("\n")):
            s.text(x + 110, 160 + i * 22, line, size=15, color=INK)
    s.arrow([(300, 95), (350, 95)])
    s.arrow([(570, 95), (620, 95)])
    s.arrow([(730, 215), (730, 270), (40, 270), (40, 95), (80, 95)], color=MUTED, label="repeat · 100 steps each", lpos=(400, 270), lcolor=MUTED)
    s.save("cycle")


def ldtl():
    s = S(1000, 400)
    s.text(20, 25, "Stage 1", size=16, color=MUTED, bold=True, anchor="start")
    s.box(20, 45, 260, 90, "Diagnostic agent", fill=ORANGE, color="white", bold=True, size=19, sub="SFT on complete records → frozen")
    s.text(20, 175, "Stage 2", size=16, color=MUTED, bold=True, anchor="start")
    s.box(20, 195, 200, 80, "Patient state s", fill="#E8ECF8", color=DARK, bold=True)
    for i, t in enumerate(["CT", "Labs", "Ultrasound"]):
        s.box(290, 165 + i * 60, 140, 46, f"try {t}", fill=LIGHT, size=15)
        s.arrow([(220, 235), (290, 188 + i * 60)], color=GRAY, w=1.5)
        s.arrow([(430, 188 + i * 60), (500, 235)], color=GRAY, w=1.5)
    s.box(500, 190, 220, 90, "Δ log p(true dx)\nper candidate test", fill="white", stroke=ORANGE, color=INK, size=16)
    s.arrow([(280, 90), (610, 90), (610, 190)], color=ORANGE, dash=True, label="frozen diagnoser scores", lpos=(450, 90), lsize=13)
    s.box(770, 190, 210, 90, "softmax(· / τ)\n= target policy", fill="white", stroke=DARK, size=16)
    s.arrow([(720, 235), (770, 235)])
    s.box(640, 320, 340, 60, "Planner π: minimise KL(target ‖ π)", fill=BLUE, color="white", bold=True, size=16)
    s.arrow([(875, 280), (875, 320)])
    s.save("ldtl_arch")


def ours():
    s = S(1110, 440)
    # left: LA-CDM
    s.text(250, 22, "LA-CDM (reproduced)", size=19, bold=True, color=MUTED)
    s.raw(f"<rect x='40' y='45' width='420' height='250' rx='18' fill='none' stroke='{GRAY}' stroke-width='2' stroke-dasharray='8 6'/>")
    s.text(250, 68, "shared LoRA · trained jointly", size=14, color=MUTED)
    s.box(80, 90, 340, 70, "HA", fill=ORANGE, color="white", bold=True, size=20)
    s.box(80, 200, 340, 70, "DA", fill=BLUE, color="white", bold=True, size=20)
    s.arrow([(250, 160), (250, 200)])
    s.box(150, 340, 200, 60, "DA's diagnosis", fill=DARK, color="white", bold=True)
    s.arrow([(250, 270), (250, 340)])
    # right: ours
    s.text(800, 22, "Ours (decoupled)", size=19, bold=True, color=BLUE)
    s.box(560, 60, 230, 120, "HA adapter", fill=ORANGE, color="white", bold=True, size=20,
          sub="own SFT · FROZEN")
    s.box(820, 60, 230, 120, "CLM HA (H4)", fill="white", stroke=ORANGE, color=ORANGE, bold=True, size=19,
          sub="frozen LLM + 2 heads")
    s.text(805, 120, "or", size=15, color=MUTED)
    s.box(620, 220, 360, 70, "New DA adapter · GRPO", fill=BLUE, color="white", bold=True, size=18)
    s.arrow([(675, 180), (720, 220)])
    s.arrow([(935, 180), (880, 220)])
    s.box(580, 340, 200, 60, "DA's diagnosis", fill=DARK, color="white", bold=True)
    s.box(820, 340, 220, 60, "HA's hypothesis", fill="white", stroke=ORANGE, color=ORANGE, bold=True)
    s.arrow([(720, 290), (690, 340)])
    s.arrow([(1050, 120), (1080, 120), (1080, 370), (1042, 370)], color=ORANGE, dash=True, w=2.5,
            label="defer", lpos=(1080, 250), lsize=15)
    s.text(800, 425, "two adapters on one Llama-3-8B · HA never updated while the DA trains", size=14, color=MUTED)
    s.save("ours_arch")


def sft_views():
    s = S(980, 260)
    s.box(20, 85, 180, 90, "1 training\npatient", fill="#E8ECF8", color=DARK, bold=True)
    views = [("History only", "no tests"), ("All tests", "complete record"), ("Random subset A", "e.g. CBC + CT"),
             ("Random subset B", "e.g. US + LFT")]
    for i, (a, b) in enumerate(views):
        y = 10 + i * 62
        s.box(280, y, 230, 50, a, fill=LIGHT, size=15, sub=None)
        s.text(395, y + 38, "", size=1)
        s.arrow([(200, 130), (280, y + 25)], color=GRAY, w=1.5)
        s.arrow([(510, y + 25), (600, 130)], color=GRAY, w=1.5)
    s.box(600, 85, 360, 90, "Target: “Hypothesis: disease”", fill=ORANGE, color="white", bold=True, size=17,
          sub="7,676 rows · SFT · keep best val. loss")
    s.save("sft_views")


def grpo():
    s = S(980, 330)
    s.box(20, 120, 170, 80, "1 patient", fill="#E8ECF8", color=DARK, bold=True)
    rolls = [("CT → appendicitis ✓", "+2 − 0.13", 1.87), ("labs → appendicitis ✓", "+2 − 0.05", 1.95),
             ("US → cholecystitis ✗", "+1 − 0.13", 0.87), ("broken format ✗", "0", 0.0)]
    mean = sum(r[2] for r in rolls) / 4
    for i, (t, r, v) in enumerate(rolls):
        y = 15 + i * 75
        s.box(260, y, 290, 56, t, fill=LIGHT, size=15)
        s.arrow([(190, 160), (260, y + 28)], color=GRAY, w=1.5)
        s.text(620, y + 28, f"r = {r}", size=15)
        a = v - mean
        col = BLUE if a > 0 else ORANGE
        s.raw(f"<rect x='{820 if a > 0 else 820 + a * 80}' y='{y + 14}' width='{abs(a) * 80}' height='28' fill='{col}' rx='4'/>")
        s.text(830 + max(a, 0) * 80 if a > 0 else 812 + a * 80, y + 28, f"{a:+.2f}", size=14, anchor="start" if a > 0 else "end")
    s.raw(f"<line x1='820' y1='5' x2='820' y2='310' stroke='{INK}' stroke-width='1.5'/>")
    s.text(820, 322, "advantage = r − group mean", size=14, color=MUTED)
    s.save("grpo")


def clm():
    s = S(1000, 368)
    s.box(20, 40, 210, 80, "HA prompt\n(history + results)", fill="#E8ECF8", color=DARK, bold=True, size=15)
    s.box(20, 230, 210, 80, "“Final diagnosis:\n<disease>” × 4", fill="#E8ECF8", color=DARK, bold=True, size=15)
    s.box(290, 20, 190, 310, "Frozen Llama-3-8B\n(+ HA adapter)", fill=LIGHT, bold=True, size=16, sub="last-token state, 4,096-d")
    s.arrow([(230, 80), (290, 80)])
    s.arrow([(230, 270), (290, 270)])
    s.box(540, 40, 170, 80, "State head\n2 res. MLP blocks", fill=BLUE, color="white", bold=True, size=14)
    s.box(540, 230, 170, 80, "Disease head\n2 res. MLP blocks", fill=ORANGE, color="white", bold=True, size=14)
    s.arrow([(480, 80), (540, 80)])
    s.arrow([(480, 270), (540, 270)])
    s.raw(f"<circle cx='840' cy='175' r='105' fill='white' stroke='{GRAY}' stroke-width='2' stroke-dasharray='6 5'/>")
    s.text(840, 300, "shared 512-d space", size=14, color=MUTED)
    s.raw(f"<circle cx='815' cy='150' r='11' fill='{BLUE}'/>")
    for (x, y, c) in ((860, 135, ORANGE), (790, 220, GRAY), (900, 210, GRAY), (770, 115, GRAY)):
        s.raw(f"<rect x='{x - 9}' y='{y - 9}' width='18' height='18' fill='{c}' transform='rotate(45 {x} {y})'/>")
    s.arrow([(822, 146), (848, 138)], color=INK, w=1.5)
    s.arrow([(710, 80), (790, 130)], color=BLUE, w=1.6)
    s.arrow([(710, 270), (780, 230)], color=ORANGE, w=1.6)
    s.text(840, 40, "cosine × temperature → softmax", size=14, color=INK)
    s.text(700, 348, "InfoNCE: pull the true disease close, push the others away", size=14, color=MUTED)
    s.save("clm_arch")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    clinician_loop(); lacdm_arch(); cycle(); ldtl(); ours(); sft_views(); grpo(); clm()
    print(sorted(p.name for p in OUT.glob("*.svg")))
