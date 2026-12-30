"""Browse the MNIST dataset.

Usage: python show_mnist.py [--split train|valid|test] [--digit 0-9]

Keys:  left/right  previous/next page     r    random page
       0-9         show only that digit   a    show all digits
       t           switch train/valid/test     q    quit
"""
import argparse
import gzip
import pickle
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).resolve().parent / "data" / "mnist.pkl.gz"
SPLITS = ["train", "valid", "test"]
ROWS, COLS = 5, 8
PAGE_SIZE = ROWS * COLS


def load_data(path=DATA_FILE):
    """Return train, valid and test splits as (images, labels) pairs by name."""
    # latin1 is needed because the pickle was written by Python 2
    with gzip.open(path, "rb") as f:
        return dict(zip(SPLITS, pickle.load(f, encoding="latin1")))


def plot_single_image(data, label):
    import matplotlib.pyplot as plt

    fig = plt.figure()
    ax = fig.gca()
    ax.axis("off")
    ax.imshow(data, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"label={label}", fontsize=9)
    plt.show()
    return fig


def get_data(data, index, set='train'):
    return data[set][0][index].reshape(28,28), data[set][1][index]


class Viewer:
    def __init__(self, data, split="train", digit=None):
        import matplotlib.pyplot as plt

        self.data = data
        self.split = split
        self.digit = digit
        self.page = 0

        self.fig, axes = plt.subplots(ROWS, COLS, figsize=(11, 8))
        self.fig.subplots_adjust(top=0.88, bottom=0.07, hspace=0.4)
        self.axes = axes.ravel()
        self.pictures = []
        for ax in self.axes:
            ax.axis("off")
            self.pictures.append(
                ax.imshow(np.zeros((28, 28)), cmap="gray", vmin=0, vmax=1)
            )
        self.fig.text(
            0.5, 0.02,
            "←/→ page   r random   0-9 filter   a all   t switch split   q quit",
            ha="center", color="gray",
        )
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.select()

    def select(self):
        """Find the images matching the current split and digit."""
        labels = self.data[self.split][1]
        if self.digit is None:
            self.indices = np.arange(len(labels))
        else:
            self.indices = np.flatnonzero(labels == self.digit)
        self.pages = -(-len(self.indices) // PAGE_SIZE)  # round up
        self.page = 0
        self.draw()

    def draw(self):
        images, labels = self.data[self.split]
        start = self.page * PAGE_SIZE
        shown = self.indices[start:start + PAGE_SIZE]
        for slot, (ax, picture) in enumerate(zip(self.axes, self.pictures)):
            visible = slot < len(shown)
            picture.set_visible(visible)
            if visible:
                i = shown[slot]
                # each image is a flat row of 784 pixels
                picture.set_data(images[i].reshape(28, 28))
                ax.set_title(f"{labels[i]}  (#{i})", fontsize=9)
            else:
                ax.set_title("")
        name = "all digits" if self.digit is None else f"digit {self.digit}"
        self.fig.suptitle(
            f"MNIST {self.split}: {name}, {len(self.indices):,} images, "
            f"page {self.page + 1} of {self.pages}"
        )
        self.fig.canvas.draw_idle()

    def on_key(self, event):
        key = event.key
        if key == "right":
            self.page = (self.page + 1) % self.pages
            self.draw()
        elif key == "left":
            self.page = (self.page - 1) % self.pages
            self.draw()
        elif key == "r":
            self.page = np.random.randint(self.pages)
            self.draw()
        elif key == "a":
            self.digit = None
            self.select()
        elif key == "t":
            self.split = SPLITS[(SPLITS.index(self.split) + 1) % len(SPLITS)]
            self.select()
        elif key is not None and key in list("0123456789"):
            self.digit = int(key)
            self.select()


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Browse the MNIST dataset.")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--digit", type=int, choices=range(10))
    args = parser.parse_args()

    # These keys are matplotlib toolbar shortcuts by default; free them up.
    for action in ("back", "forward", "home"):
        plt.rcParams[f"keymap.{action}"] = []

    print("Loading MNIST...")
    viewer = Viewer(load_data(), args.split, args.digit)  # keep a reference
    plt.show()


if __name__ == "__main__":
    main()
