from PIL import Image
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

colors_48 = [
    # ── Tier 1: first 12 (base palette — every hue + neutrals) ──
    ("Red",         (255, 0, 0)),
    ("Orange",      (255, 127, 0)),
    ("Yellow",      (255, 255, 0)),
    ("Green",       (0, 255, 0)),
    ("Cyan",        (0, 255, 255)),
    ("Blue",        (0, 0, 255)),
    ("Purple",      (128, 0, 128)),
    ("Magenta",     (255, 0, 255)),
    ("White",       (255, 255, 255)),
    ("Gray",        (128, 128, 128)),
    ("Black",       (0, 0, 0)),
    ("Brown",       (139, 69, 19)),

    # ── Tier 2: colors 13–24 (first 24 = base + light/dark of each hue) ──
    ("DarkRed",     (128, 0, 0)),
    ("LightRed",    (255, 128, 128)),
    ("DarkOrange",  (180, 90, 0)),
    ("LightOrange", (255, 190, 120)),
    ("DarkYellow",  (180, 180, 0)),
    ("LightYellow", (255, 255, 160)),
    ("DarkGreen",   (0, 128, 0)),
    ("LightGreen",  (144, 238, 144)),
    ("DarkCyan",    (0, 128, 128)),
    ("LightCyan",   (180, 255, 255)),
    ("DarkBlue",    (0, 0, 128)),
    ("LightBlue",   (128, 180, 255)),

    # ── Tier 3: colors 25–36 (first 36 = + dark/light purple, magenta, neutrals, brown) ──
    ("DarkPurple",  (64, 0, 128)),
    ("LightPurple", (200, 160, 255)),
    ("DarkMagenta", (128, 0, 128)),
    ("LightMagenta",(255, 160, 255)),
    ("LightGray",   (192, 192, 192)),
    ("DarkGray",    (64, 64, 64)),
    ("SkinLight",   (255, 220, 180)),
    ("Skin",        (224, 172, 128)),
    ("SkinDark",    (160, 100, 64)),
    ("DarkBrown",   (90, 50, 20)),
    ("LightBrown",  (190, 140, 90)),
    ("Cream",       (255, 253, 208)),

    # ── Tier 4: colors 37–48 (first 48 = + intermediate hues & accents) ──
    ("RedOrange",   (255, 64, 0)),
    ("YellowOrange",(255, 190, 0)),
    ("YellowGreen", (154, 205, 50)),
    ("GreenCyan",   (0, 200, 150)),
    ("BlueCyan",    (0, 128, 255)),
    ("BluePurple",  (75, 0, 130)),
    ("PurpleMagenta",(180, 0, 200)),
    ("Pink",        (255, 182, 193)),
    ("Teal",        (0, 128, 128)),
    ("Olive",       (128, 128, 0)),
    ("Navy",        (0, 0, 80)),
    ("Maroon",      (128, 0, 32)),
]
# Pixel art most commonly used colors: PICO-8 official 16-color palette
# Source: Lexaloffle PICO-8 fantasy console
pixel_art_colors = [
    ("Black",       (0, 0, 0)),        # #000000
    ("DarkBlue",    (29, 43, 83)),     # #1D2B53
    ("DarkPurple",  (126, 37, 83)),    # #7E2553
    ("DarkGreen",   (0, 135, 81)),     # #008751
    ("Brown",       (171, 82, 54)),    # #AB5236
    ("DarkGray",    (95, 87, 79)),     # #5F574F
    ("LightGray",   (194, 195, 199)),  # #C2C3C7
    ("White",       (255, 241, 232)),  # #FFF1E8
    ("Red",         (255, 0, 77)),     # #FF004D
    ("Orange",      (255, 163, 0)),    # #FFA300
    ("Yellow",      (255, 236, 39)),   # #FFEC27
    ("Green",       (0, 228, 54)),     # #00E436
    ("Cyan",        (41, 173, 255)),   # #29ADFF
    ("Indigo",      (131, 118, 156)),  # #83769C
    ("Pink",        (255, 119, 168)),  # #FF77A8
    ("Peach",       (255, 204, 170)),  # #FFCCAA
]

def kmeans_palette(img, k, iters=20, seed=0):
    pixels = img.reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(seed)
    centers = pixels[rng.choice(len(pixels), k, replace=False)].copy()

    for _ in range(iters):
        d = ((pixels[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d.argmin(1)
        new_centers = np.array([
            pixels[labels == j].mean(0) if np.any(labels == j) else centers[j]
            for j in range(k)
        ])
        if np.allclose(new_centers, centers, atol=1e-3):
            break
        centers = new_centers

    return centers.round().astype(np.uint8)

def dist_rgb(c1, c2):
    r1, g1, b1 = c1
    r2, g2, b2 = c2
    r1 = int(r1)
    g1 = int(g1)
    b1 = int(b1)
    r2 = int(r2)
    g2 = int(g2)
    b2 = int(b2)
    rmean = (r1 + r2) / 2
    dr, dg, db = r1 - r2, g1 - g2, b1 - b2
    return (2 + rmean/256)*dr*dr + 4*dg*dg + (2 + (255-rmean)/256)*db*db

def downsample(img, k):
    h, w = img.shape[:2]
    new_size = (max(1, w // k), max(1, h // k))
    pil = Image.fromarray(img)
    small = pil.resize(new_size, Image.BOX)
    return np.asarray(small)

def process_image(filepath, pixel_len=None, colors: int = 10, downsample_rate=10):
    img = mpimg.imread(filepath)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    img = img.copy()
    img = downsample(img, downsample_rate)
    otp = img.copy()

    main_colors = colors
    if type(colors) is type(int(0)):
        main_colors = kmeans_palette(img, colors)

    height, width = img.shape[:2]
    for x in range(0, height):
        for y in range(0, width):
            r, g, b = img[x, y]
            pixel = (r, g, b)

            dists = [dist_rgb(c, pixel) for c in main_colors]
            chosen = main_colors[dists.index(min(dists))]

            otp[x, y] = chosen

    plt.imshow(otp)
    plt.axis("off")
    plt.show()
    return otp


if __name__ == "__main__":
    process_image("example.jpg", colors=7, downsample_rate=2)
    process_image("apple.jpg", colors=10, downsample_rate=120)
    process_image("me.jpg", colors=20, downsample_rate=50)
    # process_image("example.jpg", pixel_len=2, colors=48)