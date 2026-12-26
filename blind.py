"""Create a balanced, offline two-page rating form or summarize one complete response."""

import argparse
import hashlib
import random
from pathlib import Path

ID = "Sprite pairs v1"
NAMES = ["Hero", "Non-hero", "Food", "Spell / item", "Side-facing"]
QUESTIONS = ("class", "visual")
CHOICES = ("A", "tie", "B")


def design():
    rng = random.Random(778031)
    cases = []
    for c in range(5):
        angle_first = set(rng.sample(range(4), 2))
        for i in range(4):
            cases.append((202 + i, c, 4 * c + i, "A" if i in angle_first else "B"))
    rng.shuffle(cases)
    return cases


def render():
    import torch
    from PIL import Image
    from reportlab.lib.utils import ImageReader

    from experiment2 import noise
    from robust_design import CFG, schedule
    from sample import generate, load

    torch.set_num_threads(1)
    jobs = design()
    z = noise(760031)[:20]
    out = {}
    for seed in range(202, 206):
        path = (
            Path(__file__).resolve().parent
            / "results"
            / "robust"
            / "models"
            / str(seed)
            / "linear-variance"
            / "model.pt"
        )
        net = load(path)
        for key in ("angle_5", "variance_5"):
            grid = next(
                v["grid"]
                for v in schedule(net.schedule_name).values()
                if key in v["aliases"]
            )
            labels = torch.eye(5).repeat_interleave(4, dim=0)
            raw = generate(net, z, labels, 5, CFG, grid=grid)
            out[seed, key] = ((raw + 1) * 127.5).round().clamp(0, 255).byte().numpy()
    rows = []
    h = hashlib.sha256()
    for seed, c, j, side in jobs:
        keys = ["angle_5", "variance_5"] if side == "A" else ["variance_5", "angle_5"]
        images = []
        for key in keys:
            pixels = out[seed, key][j]
            h.update(pixels.tobytes())
            images.append(
                ImageReader(Image.fromarray(pixels.repeat(12, 0).repeat(12, 1)))
            )
        rows.append((NAMES[c], *images))
    return rows, h.hexdigest()[:12]


def ballot(path):
    import reportlab
    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    fonts = Path(reportlab.__file__).parent / "fonts"
    for name in ("Vera", "VeraBd"):
        pdfmetrics.registerFont(TTFont(name, str(fonts / (name + ".ttf"))))
    rows, stamp = render()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit("Choose a new path so that existing responses are preserved.")
    doc = canvas.Canvas(str(path), pagesize=A4, invariant=True)
    doc.setTitle(ID)
    doc.setAuthor("Sprite diffusion study")
    doc.setSubject(stamp)
    w, h = A4
    ink = HexColor("#142E42")
    muted = HexColor("#475F71")
    teal = HexColor("#006D72")
    line = HexColor("#CEE0E2")
    light = HexColor("#ECF5F5")

    def text(x, y, s, size=10, bold=False, color=ink, center=False):
        doc.setFillColor(color)
        doc.setFont("VeraBd" if bold else "Vera", size)
        (doc.drawCentredString if center else doc.drawString)(x, y, s)

    for page in range(2):
        text(32, h - 37, "SPRITE STUDY    /    BLIND COMPARISON", 9, True, teal)
        text(w - 68, h - 37, f"{page + 1}  /  2", 10, True, muted)
        text(32, h - 68, "Which sprite would you choose?", 21, True)
        text(32, h - 90, "Class fit", 10, True, teal)
        text(125, h - 90, "Which sprite better matches the requested class?", 10)
        text(32, h - 106, "Visual quality", 10, True, teal)
        text(
            125,
            h - 106,
            "Which has a clearer silhouette and fewer distracting artifacts?",
            10,
        )
        text(
            32,
            h - 126,
            "Make two independent choices per row. Use Tie for no preference. Save a copy after both pages.",
            9.5,
            False,
            muted,
        )
        doc.setFillColor(light)
        doc.roundRect(31, h - 177, w - 62, 39, 4, stroke=0, fill=1)
        for x, s in [(49, "ID"), (109, "Target"), (194, "A"), (265, "B")]:
            text(x, h - 161, s, 10, True, ink, True)
        for x, s in [(365, "Class fit"), (500, "Visual quality")]:
            text(x, h - 152, s, 10, True, ink, True)
            for j, label in enumerate(["A", "Tie", "B"]):
                text(x + (j - 1) * 38, h - 170, label, 9, True, muted, True)
        for idx in range(page * 10, page * 10 + 10):
            target, a, b = rows[idx]
            y = h - 209 - 61 * (idx % 10)
            text(49, y - 3, f"{idx + 1:02d}", 9, True, muted, True)
            text(109, y - 3, target, 10, False, ink, True)
            for x, img in [(194, a), (265, b)]:
                doc.drawImage(img, x - 24, y - 24, width=48, height=48, mask=None)
            for x, question in zip([365, 500], QUESTIONS, strict=True):
                for j, option in enumerate(CHOICES):
                    doc.acroForm.radio(
                        name=f"q{idx + 1:02d}_{question}",
                        value=option,
                        tooltip=f"Pair {idx + 1}, {question}",
                        selected=False,
                        x=x + (j - 1) * 38 - 7,
                        y=y - 7,
                        size=14,
                        borderColor=muted,
                        fillColor=white,
                        textColor=teal,
                        borderWidth=0.9,
                        fieldFlags="noToggleToOff radio",
                    )
            doc.setStrokeColor(line)
            doc.setLineWidth(0.5)
            doc.line(32, y - 30, w - 32, y - 30)
        text(
            32,
            31,
            "Work independently. Keep the model settings hidden until you finish both pages.",
            8.5,
            False,
            muted,
        )
        text(w - 103, 31, stamp, 8, False, muted)
        doc.showPage()
    doc.save()
    print(path, stamp)


def score(path):
    from pypdf import PdfReader

    doc = PdfReader(path)
    if doc.metadata.title != ID or len(doc.pages) != 2:
        raise SystemExit("Unexpected ballot.")
    fields = doc.get_fields()
    expected = {f"q{i:02d}_{q}" for i in range(1, 21) for q in QUESTIONS}
    if set(fields) != expected:
        raise SystemExit("Missing or unexpected rating fields.")
    answer = {k: str(v.get("/V", "")).lstrip("/") for k, v in fields.items()}
    missing = [k for k, v in answer.items() if v not in CHOICES]
    if missing:
        raise SystemExit(f"{len(missing)} of 40 ratings missing. No results computed.")
    for q in QUESTIONS:
        counts = {"angle": 0, "time": 0, "tie": 0}
        for i, (_, _, _, side) in enumerate(design(), 1):
            choice = answer[f"q{i:02d}_{q}"]
            winner = (
                "tie" if choice == "tie" else ("angle" if choice == side else "time")
            )
            counts[winner] += 1
        print(q, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--make", type=Path)
    action.add_argument("--score", type=Path)
    a = p.parse_args()
    if a.make:
        ballot(a.make)
    else:
        score(a.score)
