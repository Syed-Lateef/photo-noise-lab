# Image Restoration · Removing Noise

## How much grain can we remove before detail disappears?

Smoothing can remove grain and also erase the fine lines we want to keep. I compared two filters against the original pixels.

> A local blur mixes the two sides of a sharp edge. A patch-based filter looks for similar patterns nearby before deciding what to average.

## What data do we have?

One clean 512 × 512 photograph by Lav Varshney. I added random brightness changes at three strengths, keeping the clean image separate as the answer key.

Source — [Camera photograph (CC0)](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera).

## How the experiment works

1. Add Gaussian noise with a fixed random seed. Clip brightness to the valid range of 0 to 255.
2. Compare a Gaussian blur with non-local means, which averages pixels whose surroundings look alike.
3. Measure reconstruction quality in decibels. A higher score means the result is closer to the clean photo.

### Inside the algorithm

The noise setting is a standard deviation in brightness levels. With a setting of 25, a typical change is on the order of 25 shades of grey. The simple blur weights pixels by distance. Non-local means compares a 7 × 7 patch to others in a 21 × 21 search area and gives similar patches more weight.

To compute peak signal-to-noise ratio (PSNR), subtract corresponding pixels, square each difference, and take their average. Call this MSE. The score is `10 log10(255² / MSE)`. An improvement of about 3 dB halves the average squared error. The table uses the full photo, while the figure zooms in to make the differences visible.

## Run the code

Use Python 3.14 in a fresh environment. The sample data comes with the installed packages. No account or GPU is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

Start with [main() in analyse.py](analyse.py) to follow the experiment from input to output. [The tests](test_analysis.py) check the calculations on small examples. Running the script regenerates the figure and both result files.

## Results

**Patch averaging reached 28.66 dB at medium noise**

| Noise SD | Noisy (dB) | Blur (dB) | Patches (dB) |
|---|---:|---:|---:|
| 10 | 28.22 | 28.79 | 32.73 |
| 25 | 20.6 | 27.17 | 28.66 |
| 45 | 15.99 | 24.54 | 25.91 |

On the same noisy image, a simple blur scored 27.17 dB and the unfiltered input scored 20.6 dB. The crops show how the filters treated edges.

![Same crop with noise, Gaussian blur and non-local means at noise level 25.](results/chart.png)

### What to keep in mind

The patch filter uses the known noise strength. On a real camera we would need to estimate it. A higher pixel score does not guarantee that everyone prefers the picture.

[Download the comparison](results/comparison.csv) · [Read the numbers as JSON](results/summary.json)
