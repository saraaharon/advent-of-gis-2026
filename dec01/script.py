import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import imageio_ffmpeg

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

CACHE_DIR = "danube_sar_2016_2026"
OUT_MP4 = "dec01_signal_danube_delta_2016_2026_v2.mp4"
YEARS = list(range(2016, 2027))

# Approximate Danube Delta bounds matching AOI [28.45, 44.55, 29.85, 45.45]
LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = 28.45, 44.55, 29.85, 45.45


def load_cached_frames(years=YEARS, cache_dir=CACHE_DIR):
    raw = {}
    min_h, min_w = None, None
    for y in years:
        path = os.path.join(cache_dir, f"delta_sar_{y}.npy")
        arr = np.load(path).astype(np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        arr = arr[..., :3]
        raw[y] = arr
        min_h = arr.shape[0] if min_h is None else min(min_h, arr.shape[0])
        min_w = arr.shape[1] if min_w is None else min(min_w, arr.shape[1])

    # Crop to common dimensions and apply subtle contrast/gamma punch
    frames = {}
    for y in years:
        cropped = raw[y][:min_h, :min_w] / 255.0
        punched = np.clip(np.power(cropped, 0.86), 0.0, 1.0)
        frames[y] = (punched * 255.0).astype(np.uint8)
    return frames


def make_delta_heatmap(curr_rgb: np.ndarray, base_rgb: np.ndarray) -> np.ndarray:
    """Computes normalized signal shift magnitude between current frame and 2016 baseline."""
    diff = np.mean(np.abs(curr_rgb.astype(np.float32) - base_rgb.astype(np.float32)), axis=2) / 255.0
    mag = np.clip(diff * 3.2, 0.0, 1.0)  # amplify subtle shifts

    # Dark void -> cyan -> magenta -> warm amber heat ramp
    r = np.clip(1.6 * np.maximum(mag - 0.35, 0.0) / 0.65, 0.0, 1.0)
    g = np.clip(0.85 * np.sin(np.clip(mag, 0.0, 1.0) * np.pi * 0.85), 0.0, 1.0)
    b = np.clip(0.95 * (1.0 - np.abs(mag - 0.35) / 0.55), 0.0, 1.0)

    # Suppress background noise slightly
    mask = np.clip((mag - 0.06) / 0.94, 0.0, 1.0) ** 0.7
    rgb = np.stack([r * mask, g * mask, b * mask], axis=-1)
    return (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def render_upgraded_mp4(frames_by_year: dict, out_path: str, hold_steps: int = 20, transition_steps: int = 12, fps: int = 24):
    years = sorted(frames_by_year.keys())
    base = frames_by_year[years[0]].astype(np.float32)

    # Precompute shift magnitude per year for the bottom signal trace
    year_shift_scores = [
        float(np.mean(np.abs(frames_by_year[y].astype(np.float32) - base)) / 255.0)
        for y in years
    ]

    sequence = []
    for i, y in enumerate(years):
        cur = frames_by_year[y].astype(np.float32)
        for s in range(hold_steps):
            sweep_pos = (s / max(1, hold_steps - 1))  # 0..1 across width
            x_prog = i / max(1, len(years) - 1)
            sequence.append((
                np.clip(cur, 0, 255).astype(np.uint8),
                f"{y}",
                f"MEAN ΔSIG: {year_shift_scores[i]:.4f}",
                x_prog,
                sweep_pos,
            ))

        if i < len(years) - 1:
            nxt = frames_by_year[years[i + 1]].astype(np.float32)
            for s in range(1, transition_steps + 1):
                alpha = s / (transition_steps + 1)
                ease = alpha * alpha * (3 - 2 * alpha)
                blend = (1.0 - ease) * cur + ease * nxt
                interp_score = (1.0 - ease) * year_shift_scores[i] + ease * year_shift_scores[i + 1]
                x_prog = (i + alpha) / max(1, len(years) - 1)
                sweep_pos = (alpha + 0.5) % 1.0
                sequence.append((
                    np.clip(blend, 0, 255).astype(np.uint8),
                    f"{y} → {years[i + 1]}",
                    f"MEAN ΔSIG: {interp_score:.4f}",
                    x_prog,
                    sweep_pos,
                ))

    bg = "#06080D"
    panel_bg = "#0B0F17"
    fig = plt.figure(figsize=(14, 8.4), dpi=130, facecolor=bg)

    # Top title strip
    fig.text(0.03, 0.955, "DEC 01 // DANUBE DELTA SAR TELEMETRY (2016–2026)",
             color="#F0F6FC", fontsize=13.5, fontweight="bold", family="monospace")
    fig.text(0.03, 0.923, "LEFT: SENTINEL-1 BACKSCATTER (R:VV G:VH B:VV-VH)   |   RIGHT: CUMULATIVE SHIFT VS. 2016 BASELINE",
             color="#7D8590", fontsize=8.5, family="monospace")

    year_badge = fig.text(0.97, 0.94, "", color="#38BDF8", fontsize=16,
                          fontweight="bold", ha="right", va="center", family="monospace")

    # Left axis: SAR RGB + coordinate grid + scanline
    ax_left = fig.add_axes([0.035, 0.275, 0.45, 0.60], facecolor=panel_bg)
    ax_left.set_title("BACKSCATTER FIELD [dB]", color="#94A3B8", fontsize=9, loc="left", family="monospace", pad=6)
    ax_left.tick_params(colors="#64748B", labelsize=7.5)
    ax_left.grid(True, color="#1E293B", linestyle="--", linewidth=0.5, alpha=0.6)
    for sp in ax_left.spines.values():
        sp.set_color("#1E293B")

    # Right axis: Cumulative shift anomaly vs 2016
    ax_right = fig.add_axes([0.52, 0.275, 0.445, 0.60], facecolor=panel_bg)
    ax_right.set_title("ANOMALY / SHIFT MAGNITUDE |Δ vs 2016|", color="#E879F9", fontsize=9, loc="left", family="monospace", pad=6)
    ax_right.tick_params(colors="#64748B", labelsize=7.5)
    ax_right.grid(True, color="#1E293B", linestyle=":", linewidth=0.5, alpha=0.5)
    for sp in ax_right.spines.values():
        sp.set_color("#1E293B")

    # Bottom axis: Signal shift trace across 2016-2026
    ax_trace = fig.add_axes([0.035, 0.085, 0.93, 0.125], facecolor=panel_bg)
    ax_trace.set_title("DECADE SIGNAL VARIANCE TRACE", color="#94A3B8", fontsize=8, loc="left", family="monospace", pad=4)
    ax_trace.tick_params(colors="#64748B", labelsize=7)
    ax_trace.set_xlim(years[0], years[-1])
    y_min_tr = min(year_shift_scores) * 0.85
    y_max_tr = max(year_shift_scores) * 1.15
    ax_trace.set_ylim(y_min_tr, y_max_tr)
    ax_trace.set_xticks(years)
    ax_trace.set_xticklabels([str(y) for y in years], family="monospace")
    ax_trace.grid(True, color="#1E293B", linestyle=":", linewidth=0.5, alpha=0.5)
    for sp in ax_trace.spines.values():
        sp.set_color("#1E293B")

    ax_trace.plot(years, year_shift_scores, color="#334155", lw=1.2, ls="--", zorder=1)
    active_line, = ax_trace.plot([], [], color="#38BDF8", lw=2.0, zorder=2)
    active_dot, = ax_trace.plot([], [], marker="o", markersize=6, color="#FBBF24", markeredgecolor="#06080D", zorder=3)
    stat_txt = fig.text(0.97, 0.222, "", color="#FBBF24", fontsize=8.5, ha="right", family="monospace")

    # Credits footer
    fig.text(0.035, 0.025, "#ADVENTOFGIS 2026",
             color="#38BDF8", fontsize=7.5, fontweight="bold", ha="left", family="monospace")
    fig.text(0.97, 0.025, "AUTHOR: SARA AHARON   |   DATA: COPERNICUS SENTINEL-1 SAR (2016–2026)",
             color="#7D8590", fontsize=7.5, ha="right", family="monospace")

    extent = [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]
    init_rgb, init_label, init_stat, init_x, init_sweep = sequence[0]
    init_delta = make_delta_heatmap(init_rgb, base)

    im_left = ax_left.imshow(init_rgb, extent=extent, origin="upper", aspect="auto", zorder=1)
    scan_line = ax_left.axvline(LON_MIN + init_sweep * (LON_MAX - LON_MIN), color="#38BDF8", lw=0.9, alpha=0.45, zorder=3)

    im_right = ax_right.imshow(init_delta, extent=extent, origin="upper", aspect="auto", zorder=1)

    year_badge.set_text(init_label)
    stat_txt.set_text(init_stat)
    cur_x = years[0] + init_x * (years[-1] - years[0])
    cur_y = float(np.interp(cur_x, years, year_shift_scores))
    active_line.set_data([years[0], cur_x], [year_shift_scores[0], cur_y])
    active_dot.set_data([cur_x], [cur_y])

    def update(idx):
        frame_rgb, label, stat_label, x_prog, sweep_pos = sequence[idx]
        delta_rgb = make_delta_heatmap(frame_rgb, base)

        im_left.set_data(frame_rgb)
        im_right.set_data(delta_rgb)
        scan_line.set_xdata([LON_MIN + sweep_pos * (LON_MAX - LON_MIN)])

        year_badge.set_text(label)
        stat_txt.set_text(stat_label)

        cx = years[0] + x_prog * (years[-1] - years[0])
        cy = float(np.interp(cx, years, year_shift_scores))
        # Build smooth path up to cx
        past_years = [yr for yr in years if yr <= cx]
        past_vals = [val for yr, val in zip(years, year_shift_scores) if yr <= cx]
        xs = past_years + [cx]
        ys = past_vals + [cy]
        active_line.set_data(xs, ys)
        active_dot.set_data([cx], [cy])

        return [im_left, im_right, scan_line, year_badge, stat_txt, active_line, active_dot]

    anim = animation.FuncAnimation(fig, update, frames=len(sequence), interval=1000 / fps, blit=False)
    writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    anim.save(out_path, writer=writer, dpi=130)
    plt.close(fig)
    print(f"Saved upgraded MP4 to {out_path}")


if __name__ == "__main__":
    cached = load_cached_frames()
    render_upgraded_mp4(cached, OUT_MP4, hold_steps=20, transition_steps=12, fps=24)
