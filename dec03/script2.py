"""
Render door03_scene.html frame by frame -> door03.mp4 (with music if door03_music.mp3 exists).
Run from the dec_3 folder (where door03_scene.html and door03_data/ live):
    pip install playwright
    playwright install chromium
    python door03_capture.py
"""
import functools
import http.server
import os
import subprocess
import threading

from playwright.sync_api import sync_playwright

DUR, FPS, SIZE = 18, 30, 1080          # 1080x1080 square; change SIZE for other crops
MUSIC = "door03_music.mp3"             # optional (e.g. Smetana - Vltava, CC/PD recording)
os.makedirs("frames", exist_ok=True)


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(Quiet, directory="."))
threading.Thread(target=srv.serve_forever, daemon=True).start()

with sync_playwright() as p:
    b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader",
                                "--ignore-gpu-blocklist", "--enable-webgl"])
    page = b.new_page(viewport={"width": SIZE, "height": SIZE}, device_scale_factor=1)
    page.on("console", lambda m: print("[browser]", m.text) if m.type in ("error", "warning") else None)
    page.goto("http://127.0.0.1:8765/door03_scene.html?capture")
    page.wait_for_function("window.READY === true", timeout=60000)
    n = DUR * FPS
    for i in range(n):
        page.evaluate("t => renderFrame(t)", i / FPS)
        page.screenshot(path=f"frames/f{i:04d}.png")
        if i % 30 == 0:
            print(f"frame {i}/{n}")
    b.close()

cmd = ["ffmpeg", "-y", "-framerate", str(FPS), "-i", "frames/f%04d.png"]
if os.path.exists(MUSIC):
    cmd += ["-i", MUSIC, "-af", f"afade=t=in:d=1,afade=t=out:st={DUR-2}:d=2", "-c:a", "aac", "-b:a", "192k", "-shortest"]
cmd += ["-t", str(DUR), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "door03.mp4"]
subprocess.run(cmd, check=True)
print("done -> door03.mp4")
