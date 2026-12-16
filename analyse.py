"""How much grain can we remove before detail disappears?"""

from pathlib import Path
import csv
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "results"


def save(rows, headings, fig):
    """Export the measurements behind the comparison and a portable figure."""
    OUT.mkdir(exist_ok=True)
    records = [dict(zip(headings, row, strict=True)) for row in rows]
    with (OUT / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headings, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    text = json.dumps(records, indent=2, allow_nan=False, default=lambda x: x.item())
    (OUT / "summary.json").write_text(text + "\n")
    fig.savefig(OUT / "chart.png", dpi=140, facecolor="#f4f7fc")
    plt.close(fig)
    print(text)


from skimage import data
import cv2 as cv


def corrupt(image, sigma, rng):
    # Add in floating point so dark pixels cannot wrap around to white.
    return (
        np.clip(image + rng.normal(0, sigma, image.shape), 0, 255)
        .round()
        .astype(np.uint8)
    )


def restore(noisy, sigma):
    blur = cv.GaussianBlur(noisy, (5, 5), 1.1)
    patches = cv.fastNlMeansDenoising(noisy, None, 0.9 * sigma, 7, 21)
    return blur, patches


def psnr(clean, estimate):
    mse = np.mean((clean.astype(float) - estimate) ** 2)
    return float("inf") if mse == 0 else round(float(10 * np.log10(255**2 / mse)), 2)


def main():
    clean = data.camera()
    rng = np.random.default_rng(42)
    rows = []
    for sigma in (10, 25, 45):
        noisy = corrupt(clean, sigma, rng)
        blur, patches = restore(noisy, sigma)
        rows.append([sigma, *[psnr(clean, x) for x in (noisy, blur, patches)]])
        if sigma == 25:
            fig, axes = plt.subplots(1, 3, figsize=(9, 4.5), layout="constrained")
            for ax, img, name in zip(
                axes, [noisy, blur, patches], ["Noisy", "Blur", "Patch average"]
            ):
                ax.imshow(img[100:260, 160:320], cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
                ax.set_title(name, fontsize=16)
    save(rows, ["Noise SD", "Noisy (dB)", "Blur (dB)", "Patches (dB)"], fig)


if __name__ == "__main__":
    main()
