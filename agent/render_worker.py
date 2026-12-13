"""Fixed renderer, run via stdin inside the offline worker only."""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

PREVIEW = Path("/workspace/preview")
issues = []


def slides(path):
    from pptx import Presentation

    deck = Presentation(path)
    count = len(deck.slides)
    if not 1 <= count <= 60:
        raise ValueError("Use between 1 and 60 slides per deck.")
    for number, slide in enumerate(deck.slides, 1):
        for shape in slide.shapes:
            if None in (shape.left, shape.top, shape.width, shape.height):
                continue
            if (min(shape.left, shape.top) < -1000 or shape.left + shape.width > deck.slide_width + 1000
                    or shape.top + shape.height > deck.slide_height + 1000):
                issues.append(f"Slide {number}, {shape.name} extends outside the canvas.")
    subprocess.run(["soffice", "-env:UserInstallation=file:///tmp/profile", "--headless", "--convert-to",
                    "pdf", "--outdir", "/tmp", str(path)], check=True, timeout=50)
    pdf = Path("/tmp") / path.with_suffix(".pdf").name
    subprocess.run(["pdftoppm", "-png", "-scale-to", "1280", "-l", str(count), str(pdf),
                    str(PREVIEW / "slide")], check=True, timeout=60)
    files = sorted(PREVIEW.glob("slide-*.png"), key=lambda p: int(p.stem.split("-")[1]))
    if len(files) != count:
        raise ValueError("Slide count changed during PDF conversion.")
    return files


def website(path):
    from playwright.sync_api import sync_playwright

    files = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/chromium", args=["--disable-gpu"])
        for label, width, height in [("desktop", 1440, 900), ("mobile", 390, 844)]:
            page = browser.new_page(viewport={"width": width, "height": height}, reduced_motion="reduce")
            page.set_default_timeout(12000)
            page.on("pageerror", lambda error: issues.append(f"{label} script error: {str(error)[:200]}"))
            page.on("requestfailed", lambda req: issues.append(f"{label} missing resource: {req.url[:150]}"))
            page.goto(path.as_uri(), wait_until="load")
            page.evaluate("document.fonts.ready")
            overflow, missing, size = page.evaluate("""() => [
                document.documentElement.scrollWidth > innerWidth + 1,
                [...document.images].filter(img => !img.naturalWidth).length,
                document.documentElement.scrollHeight
            ]""")
            if overflow:
                issues.append(f"{label} has horizontal overflow.")
            if missing:
                issues.append(f"{label} has {missing} missing images.")
            if size > 6000:
                issues.append(f"{label} preview truncated at 6000px.")
            image = PREVIEW / (label + ".png")
            page.screenshot(path=str(image), animations="disabled", full_page=True,
                            clip=dict(x=0, y=0, width=width, height=min(max(height, size), 6000)))
            files.append(image)
            page.close()
        browser.close()
    return files


if __name__ == "__main__":
    Path("/tmp/home").mkdir(exist_ok=True)
    document = Path("/workspace/output") / sys.argv[1]
    images = slides(document) if document.suffix.lower() == ".pptx" else website(document)
    for file in images:
        with Image.open(file) as image:
            image.verify()
    (PREVIEW / "report.json").write_text(json.dumps({"images": [p.name for p in images], "issues": issues[:50]}))
