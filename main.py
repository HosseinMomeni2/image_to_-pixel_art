from PIL import Image
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import color_colections # Two useful color colections for static color selection

def kmeans_palette(img, k, iters=20, seed=0):
    # pixels = img.reshape(-1, 3).astype(np.float32)
    pixels = np.unique(img.reshape(-1, 3).astype(np.float32), axis=0)
    # print(pixels)
    # plt.scatter(pixels[:, 0], pixels[:, 1], c=np.clip(pixels / 255.0, 0, 1), s=4, linewidths=0)
    # plt.show()
    # plt.scatter(pixels[:, 0], pixels[:, 2], c=np.clip(pixels / 255.0, 0, 1), s=4, linewidths=0)
    # plt.show()
    # plt.scatter(pixels[:, 1], pixels[:, 2], c=np.clip(pixels / 255.0, 0, 1), s=4, linewidths=0)
    # plt.show()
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

    print(centers)
    plt.scatter(pixels[:, 0], pixels[:, 1], c=np.clip(pixels / 255.0, 0, 1), s=4, linewidths=0)
    plt.scatter(centers[:, 0], centers[:, 1], marker="x", s=120, linewidths=2)
    plt.show()

    return centers.round().astype(np.uint8)

def dist_rgb(c1, c2):
    r1, g1, b1 = map(int, c1)
    r2, g2, b2 = map(int, c2)
    rmean = (r1 + r2) / 2
    dr, dg, db = r1 - r2, g1 - g2, b1 - b2
    return (2 + rmean/256)*dr*dr + 4*dg*dg + (2 + (255-rmean)/256)*db*db

def downsample(img, k):
    h, w = img.shape[:2]
    new_size = (max(1, w // k), max(1, h // k))
    pil = Image.fromarray(img)
    small = pil.resize(new_size, Image.BOX)
    return np.asarray(small)

def process_image(filepath, colors: int = 10, downsample_rate=10):
    img = mpimg.imread(filepath)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    img = img.copy()
    img = downsample(img, downsample_rate)
    otp = img.copy()

    main_colors = colors
    if isinstance(colors, int):
        main_colors = kmeans_palette(img, colors)
    elif not (
        isinstance(colors, np.ndarray)
        and colors.dtype == np.uint8
        and colors.ndim == 2
        and colors.shape[1] == 3
    ):
        raise TypeError(
            f"colors must be an (N, 3) uint8 ndarray, got "
            f"{type(colors).__name__} dtype={getattr(colors, 'dtype', None)} "
            f"shape={getattr(colors, 'shape', None)}"
        )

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
    # img = mpimg.imread("example.jpg")
    # if img.dtype != np.uint8:
    #     img = (img * 255).astype(np.uint8)
    # if img.ndim == 3 and img.shape[2] == 4:
    #     img = img[..., :3]
    # img = img.copy()
    # print(type(kmeans_palette(img, 3)[0][0]))

    # process_image("example.jpg", colors=7, downsample_rate=2)
    process_image("apple.jpg", colors=5, downsample_rate=120)
    # process_image("me.jpg", colors=20, downsample_rate=50)
    # process_image("example.jpg", pixel_len=2, colors=48)