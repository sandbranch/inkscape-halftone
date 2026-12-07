"""Figures for the inkscape-halftone page, made by the extension itself
(through inkex, as Inkscape runs it) on synthetic test images drawn here:
a 0-100 % ramp and a shaded ball. No photos.

Run: PYTHONPATH=/usr/share/inkscape/extensions REPO=<checkout> python3 ht_figs.py OUT"""
import tempfile, base64, io, os, re, sys
REPO = os.environ.get("REPO") or os.path.expanduser("~/src/inkscape-halftone")  # a checkout of the code branch
sys.path.insert(0, REPO)
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import inkex
from halftone import Halftone
import dither

OUT = sys.argv[1]
TMP = tempfile.mkdtemp()
os.makedirs(OUT, exist_ok=True)


def uri(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def run(img_uri, w, h, args):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
           f'width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">'
           f'<image id="im" x="0" y="0" width="{w}" height="{h}" xlink:href="{img_uri}"/></svg>')
    p = os.path.join(TMP, "in.svg")
    with open(p, "w") as f:
        f.write(svg)
    os.environ["DOCUMENT_PATH"] = p
    out = io.BytesIO()
    Halftone().run([*args, p], output=out)
    return inkex.load_svg(io.BytesIO(out.getvalue())).getroot()


def result_png(root, name):
    node = root.xpath("//*[@data-halftone-for]|//*[contains(@id,'halftone')]")
    img = [n for n in root.iter() if isinstance(n, inkex.Image) and n.get("id") != "im"][0]
    data = base64.b64decode(img.get("xlink:href").split(",", 1)[1])
    with open(os.path.join(OUT, name + ".png"), "wb") as f:
        f.write(data)
    return Image.open(io.BytesIO(data)).size


def result_svg(root, name, w, h, color="#000"):
    paths = [n for n in root.iter() if isinstance(n, inkex.PathElement)]
    d = paths[0].get("d")
    tr = paths[0].get("transform") or ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w*10}" height="{h*10}">'
           f'<defs><clipPath id="c"><rect width="{w}" height="{h}"/></clipPath></defs>'
           f'<g clip-path="url(#c)"><path transform="{tr}" fill="{color}" d="{d}"/></g></svg>')
    with open(os.path.join(OUT, name + ".svg"), "w") as f:
        f.write(svg)
    return len(svg)


# the ramp: 40 x 4 mm, white to black
RW, RH = 40, 4
ramp = np.tile(np.linspace(255, 0, 800), (80, 1)).round().astype(np.uint8)
ramp_uri = uri(ramp)
RAMPS = [
    ("floyd-steinberg", []), ("jarvis", []), ("stucki", []), ("sierra", []),
    ("sierra-lite", []), ("atkinson", []), ("ordered", ["--bayer=8"]),
    ("ordered", ["--bayer=2"]), ("threshold", []),
    ("screen", ["--spot=round"]), ("screen", ["--spot=diamond"]), ("screen", ["--spot=line"]),
]
for method, extra in RAMPS:
    name = "ramp-" + method + "".join("-" + a.split("=")[1] for a in extra)
    root = run(ramp_uri, RW, RH, [f"--method={method}", *extra])
    print(name, result_png(root, name))
for method in ("dots", "lines"):
    root = run(ramp_uri, RW, RH, [f"--method={method}", "--cell=0.8"])
    print("ramp-" + method, result_svg(root, "ramp-" + method, RW, RH))

# the ball: 25 x 25 mm, a lit sphere on a soft floor
N = 500
y, x = (np.mgrid[0:N, 0:N] + 0.5) / N
bg = 0.25 + 0.55 * y  # floor darkening downwards
cx, cy, r = 0.5, 0.46, 0.36
dx, dy = (x - cx) / r, (y - cy) / r
inside = dx**2 + dy**2 < 1
z = np.sqrt(np.clip(1 - dx**2 - dy**2, 0, 1))
light = np.array([-0.5, -0.6, 0.62]); light /= np.linalg.norm(light)
lam = np.clip(dx * light[0] + dy * light[1] + z * light[2], 0, 1)
ball = 0.06 + 0.86 * lam + 0.25 * lam**30
shadow = np.exp(-(((x - 0.58) / 0.30) ** 2 + ((y - 0.86) / 0.06) ** 2))
floor = (1 - bg) * (1 - 0.55 * shadow)
val = np.where(inside, np.clip(ball, 0, 1), floor)
ball_png = (val * 255).round().astype(np.uint8)
Image.fromarray(ball_png).save(os.path.join(OUT, "ball-original.png"))
ball_uri = uri(ball_png)
BW = 25
for method, extra in [("floyd-steinberg", []), ("atkinson", []), ("ordered", ["--bayer=8"]),
                      ("screen", ["--spot=round", "--cell=0.6"])]:
    name = "ball-" + method
    root = run(ball_uri, BW, BW, [f"--method={method}", "--dpi=254", *extra])
    print(name, result_png(root, name))
for method, cell in (("dots", 0.9), ("lines", 0.9)):
    root = run(ball_uri, BW, BW, [f"--method={method}", f"--cell={cell}", "--angle=45"])
    print("ball-" + method, result_svg(root, "ball-" + method, BW, BW))

# the title, set in DejaVu Serif Bold, darkness falling off to the right,
# then Floyd-Steinberg from dither.py
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed-Bold.ttf", 150)
W, H = 760, 170
mask = Image.new("L", (W, H), 0)
ImageDraw.Draw(mask).text((4, -8), "Halftone", font=font, fill=255)
m = np.asarray(mask) / 255
ramp_t = np.linspace(1.0, 0.30, W)[None, :]
dark = m * ramp_t
dots = dither.error_diffusion(dark, "floyd-steinberg")
Image.fromarray(~dots).save(os.path.join(OUT, "title.png"))
print("title", dots.shape)
