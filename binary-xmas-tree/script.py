import random
from PIL import Image, ImageDraw, ImageFont

# ---- settings ----
BINARY = False
UPSIDE_DOWN = False    # flip the tree
FRAMES = 40
FRAME_MS = 250
OUT = "xmas_tree_compact.gif"
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"  # on Windows: "C:/Windows/Fonts/consola.ttf"
MESSAGE = "Happy Holidays!"

W, H = 41, 24
TREE_ROWS = 13
CX = W // 2
CELL_W, CELL_H = 14, 26

BG = (12, 12, 12)
GREEN = (19, 161, 14)
DARK_GREEN = (20, 90, 40)
BROWN = (193, 156, 0)
WHITE = (242, 242, 242)
YELLOW = (249, 241, 165)
RED = (231, 72, 86)
LIGHTS = [(231, 72, 86), (249, 241, 165), (59, 120, 255), (180, 0, 158), (97, 214, 214)]

random.seed(7)
font = ImageFont.truetype(FONT_PATH, 23)


def flip(y):
    return 20 - y if UPSIDE_DOWN else y


# tree body
body, spots = {}, []
for i in range(TREE_ROWS):
    y = 4 + i
    for x in range(CX - i, CX + i + 1):
        ch = "1"
        body[(x, flip(y))] = ch
        if i > 1 and random.random() < 0.18:
            spots.append((x, flip(y)))

trunk_top = 4 + TREE_ROWS
trunk = [(x, flip(y)) for y in (trunk_top, trunk_top + 1) for x in (CX - 1, CX, CX + 1)]
star_pos = (CX, flip(3))
snow = [[random.randrange(W), random.randrange(H)] for _ in range(45)]


def render(frame):
    img = Image.new("RGB", (576, 624), BG)
    d = ImageDraw.Draw(img)

    def put(pos, ch, color):
        x, y = pos
        d.text((x * CELL_W + 1, y * CELL_H), ch, font=font, fill=color)

    for f in snow:
        put((f[0], f[1]), random.choice([".", "*", "·"]), WHITE)
        f[1] += 1
        f[0] = (f[0] + random.choice([-1, 0, 0, 1])) % W
        if f[1] >= H:
            f[0], f[1] = random.randrange(W), 0

    for pos, ch in body.items():
        if BINARY:
            ch = random.choice("01") if random.random() < 0.15 else ch
            body[pos] = ch
        put(pos, ch, GREEN)
    for pos in trunk:
        put(pos, "#", BROWN)
    for s in spots:
        if random.random() < 0.6:
            put(s, "0", random.choice(LIGHTS))
    put(star_pos, "*" if frame % 2 else "+", YELLOW)

    for i, c in enumerate(MESSAGE):
        put((CX - len(MESSAGE) // 2 + i, H - 1), c, RED)
    return img


frames = [render(i) for i in range(FRAMES)]
frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
print("saved", OUT)

import imageio.v2 as iio, numpy as np
with iio.get_writer("xmas_tree_compact.mp4", fps=4, ffmpeg_params=["-pix_fmt", "yuv420p"]) as w:
    for _ in range(3):
        for f in frames:
            w.append_data(np.array(f))
print("saved xmas_tree_compact.mp4")
