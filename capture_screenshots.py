import math
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parent / "results" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)

# strokes in unit square (0..1), y down
def arc(cx, cy, rx, ry, a0, a1, n=30):
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]

DIGITS = {
    "0": [arc(0.5, 0.5, 0.26, 0.4, 0, 360, 40)],
    "1": [[(0.40, 0.25), (0.55, 0.1), (0.55, 0.92)]],
    "3": [arc(0.45, 0.30, 0.25, 0.2, -150, 90, 20) + arc(0.45, 0.70, 0.28, 0.22, -90, 150, 20)],
    "7": [[(0.2, 0.12), (0.8, 0.12), (0.4, 0.9)]],
}

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 900, "height": 720}, device_scale_factor=2)
    pg.goto("http://127.0.0.1:5000/")
    pg.screenshot(path=str(OUT / "01_app_empty.png"))
    box = pg.locator("#pad").bounding_box()

    def draw(strokes):
        for s in strokes:
            pts = [(box["x"] + x * box["width"], box["y"] + y * box["height"]) for x, y in s]
            pg.mouse.move(*pts[0]); pg.mouse.down()
            for pt in pts[1:]:
                pg.mouse.move(*pt, steps=2)
            pg.mouse.up()

    for i, (name, strokes) in enumerate(DIGITS.items(), start=2):
        pg.click("#clearBtn")
        draw(strokes)
        pg.wait_for_timeout(900)
        pred = pg.inner_text("#bigDigit"); conf = pg.inner_text("#conf")
        print(f"drew {name} -> predicted {pred} ({conf})")
        pg.screenshot(path=str(OUT / f"0{i}_app_draw_{name}.png"))
    b.close()
