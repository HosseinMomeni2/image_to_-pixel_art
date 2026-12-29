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

def filter(img, window):
    w = np.asarray(window, dtype=np.float32)
    kh, kw = w.shape
    H, W, C = img.shape
    out = img.astype(np.float32).copy()

    # shape: (H-kh+1, W-kw+1, C, kh, kw)
    windows = sliding_window_view(img.astype(np.float32), (kh, kw), axis=(0, 1))
    # contract over the kernel axes (last two), broadcasting w over channels
    filtered = np.einsum('xycij,ij->xyc', windows, w)

    out[:H-kh+1, :W-kw+1] = filtered
    return out


def blur(img, size):
    k = float(size * size)
    b = np.full((size, size), 1.0 / k, dtype=np.float32)
    return filter(img, b)

def vector_distance(a, b):
    return sum((int(x) - int(y)) ** 2 for x, y in zip(a, b))

def downsample(img, k):
    h, w = img.shape[:2]
    new_size = (max(1, w // k), max(1, h // k))
    pil = Image.fromarray(img)
    small = pil.resize(new_size, Image.BOX)
    return np.asarray(small)

def process_image(filepath, pixel_len=None, colors: int = 24, downsample_rate=10):
    if colors == 0:
        main_colors = pixel_art_colors
    else:
        main_colors = colors_48[0 : colors]

    img = mpimg.imread(filepath)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    img = img.copy()
    img = downsample(img, downsample_rate)
    otp = img.copy()

    height, width = img.shape[:2]
    for x in range(0, height):
        for y in range(0, width):
            r, g, b = img[x, y]
            pixel = (r, g, b)

            dists = [vector_distance(c[1], pixel) for c in main_colors]
            chosen = main_colors[dists.index(min(dists))][1]

            otp[x:x+pixel_len, y:y+pixel_len] = chosen

    plt.imshow(otp)
    plt.axis("off")
    plt.show()
    return otp


if __name__ == "__main__":
    process_image("me.jpg", pixel_len=3, colors=48, downsample_rate=30)
    # process_image("example.jpg", pixel_len=2, colors=48)