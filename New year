"""Code fireworks: goodbye 2026, hello 2027.
Run:  pip install numpy pillow imageio imageio-ffmpeg
      python fireworks_2027.py
"""
import argparse
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZE, FPS, SECONDS = 1080, 30, 13
COLORS = np.array([[255, 90, 90], [255, 200, 60], [90, 220, 255],
                   [190, 120, 255], [100, 255, 160], [255, 120, 200]], float)
rng = np.random.default_rng(2027)


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def text_points(text, count):
    """Pick random pixels inside the text: the targets for the particles."""
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).text((SIZE / 2, SIZE / 2), text, 255, font(330), anchor="mm")
    ys, xs = np.nonzero(np.array(mask) > 128)
    idx = rng.choice(len(xs), count, replace=False)
    return np.column_stack([xs[idx], ys[idx]]).astype(float)


def burst(center, n):
    """Particles exploding in all directions from one point."""
    angle = rng.uniform(0, 2 * np.pi, n)
    speed = 14 * np.sqrt(rng.uniform(0.05, 1, n))
    vel = np.column_stack([np.cos(angle), np.sin(angle)]) * speed[:, None]
    return np.tile(center, (n, 1)).astype(float), vel


def caption(img, text, y, size, alpha):
    if alpha <= 0:
        return
    shade = int(255 * min(alpha, 1))
    ImageDraw.Draw(img).text((SIZE / 2, y), text, (shade,) * 3, font(size), anchor="mm")


def main(output):
    per_burst = 600
    # (start second, centre)
    bursts = [(0.6, (300, 380)), (1.4, (780, 300)), (2.2, (540, 520)),
              (3.0, (260, 700)), (3.6, (820, 660)), (4.2, (540, 320))]
    total = per_burst * len(bursts)
    pos = np.zeros((total, 2))
    vel = np.zeros((total, 2))
    color = np.repeat(COLORS[:len(bursts)], per_burst, axis=0)
    alive = np.zeros(total, bool)
    targets = text_points("2027", total)

    stars = rng.integers(0, SIZE, (250, 2))
    trail = np.zeros((SIZE, SIZE, 3), float)
    launched = set()
    gather_at = 5.4

    with imageio.get_writer(output, fps=FPS, quality=7, macro_block_size=8) as video:
        for frame in range(FPS * SECONDS):
            t = frame / FPS
            for i, (start, centre) in enumerate(bursts):
                if t >= start and i not in launched:
                    part = slice(i * per_burst, (i + 1) * per_burst)
                    pos[part], vel[part] = burst(centre, per_burst)
                    alive[part] = True
                    launched.add(i)

            if t < gather_at:                      # physics: drag + gravity
                vel[alive] *= 0.95
                vel[alive, 1] += 0.12
            else:                                  # spring pulls towards "2027"
                k = 0.004 + 0.02 * min((t - gather_at) / 2, 1)
                vel += (targets - pos) * k
                vel *= 0.82
            pos[alive] += vel[alive]

            trail *= 0.78 if t < gather_at + 1.5 else 0.55
            xy = pos[alive].astype(int)
            inside = ((xy >= 0) & (xy < SIZE - 2)).all(axis=1)
            xy, c = xy[inside], color[alive][inside]
            for dx in range(3):
                for dy in range(3):
                    trail[xy[:, 1] + dy, xy[:, 0] + dx] = c

            sharp = Image.fromarray(trail.astype(np.uint8))
            glow = np.array(sharp.filter(ImageFilter.GaussianBlur(9)), float)
            sky = np.array([6, 8, 24], float) + trail + glow * 1.4
            sky[stars[:, 1], stars[:, 0]] += rng.uniform(60, 160, (len(stars), 1))
            img = Image.fromarray(np.clip(sky, 0, 255).astype(np.uint8))

            caption(img, "Goodbye, 2026", 100, 64, min(t, (5 - t)))
            caption(img, "Thank you for every bug and every lesson.", 980, 36,
                    min(t - 1, (5 - t)))
            caption(img, "Happy New Year!", 240, 80, t - 8)
            caption(img, "New year. New commits. New goals.", 830, 42, t - 9)
            caption(img, "New life! New beginning!", 940, 48, t - 10)
            video.append_data(np.array(img))


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--output", default="happy_new_year_2027.mp4")
    a = args.parse_args()
    main(a.output)
