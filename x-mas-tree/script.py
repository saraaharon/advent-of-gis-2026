import random
import sys
import time

W, H = 41, 24          # scene size
TREE_ROWS = 13
CX = W // 2

RESET = "\033[0m"
GREEN = "\033[32m"
BROWN = "\033[33m"
WHITE = "\033[97m"
YELLOW = "\033[93m"
LIGHTS = ["\033[91m", "\033[93m", "\033[94m", "\033[95m", "\033[96m"]  # red, yellow, blue, magenta, cyan


def build_tree():
    """Return {(x, y): char} for the tree body and a list of light spots."""
    body, spots = {}, []
    top = 4
    for i in range(TREE_ROWS):
        y = top + i
        for x in range(CX - i, CX + i + 1):
            body[(x, y)] = "1"
            if i > 1 and random.random() < 0.18:
                spots.append((x, y))
    return body, spots


def main():
    random.seed(7)
    body, spots = build_tree()
    trunk_top = 4 + TREE_ROWS
    trunk = [(x, y) for y in (trunk_top, trunk_top + 1) for x in (CX - 1, CX, CX + 1)]
    snow = [[random.randrange(W), random.randrange(H)] for _ in range(45)]
    spot_color = {s: random.choice(LIGHTS) for s in spots}

    sys.stdout.write("\033[2J\033[?25l")  # clear + hide cursor
    try:
        frame = 0
        while True:
            grid = {}

            # snow
            for f in snow:
                grid[(f[0], f[1])] = (random.choice([".", "*", "·"]), WHITE)
                f[1] += 1
                f[0] += random.choice([-1, 0, 0, 1])
                if f[1] >= H:
                    f[0], f[1] = random.randrange(W), 0
                f[0] %= W

            # tree + trunk
            for pos, ch in body.items():
                grid[pos] = (ch, GREEN)
            for pos in trunk:
                grid[pos] = ("#", BROWN)

            # blinking lights
            for s in spots:
                if random.random() < 0.6:
                    spot_color[s] = random.choice(LIGHTS)
                    grid[s] = ("0", spot_color[s])

            # twinkling star
            grid[(CX, 3)] = (("*" if frame % 2 else "+"), YELLOW)

            # little message
            msg = "Happy Holidays!"
            for i, c in enumerate(msg):
                grid[(CX - len(msg) // 2 + i, H - 1)] = (c, "\033[91m")

            # draw
            out = ["\033[H"]
            for y in range(H):
                line = []
                for x in range(W):
                    ch, col = grid.get((x, y), (" ", ""))
                    line.append(f"{col}{ch}{RESET}" if col else " ")
                out.append("".join(line))
            sys.stdout.write("\n".join(out) + "\n")
            sys.stdout.flush()

            frame += 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h" + RESET + "\n")  # show cursor again


if __name__ == "__main__":
    main()
