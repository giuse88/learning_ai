# Neural Net Notes — project handoff

Updated 30 December 2026 against the working tree based on `5b8bcb3` in `learning_ai/neural_net`.

## Resume on another computer

Copy this directory, including `data/`, `blog/` and this file, or sync it through Git. The local script currently sets 1,000 epochs. Check that this change and the updated notes have been synced. Check `git status -sb` and `git log -1 --oneline` before continuing. Recreate the Python environment locally.

Start the next conversation with this prompt:

> Read neural_net/agent.md and compare it with the current code. We're learning neural networks from first principles in NumPy. We last discussed why mini-batches are slow. Explain how to vectorise one batch using our column-vector notation before changing the code.

The goal is to understand the mathematics and keep the Python easy to follow. Preserve the user's initialization, indexing and optional full-batch behaviour when experimenting. Explain any proposed changes to the maths. The next optimisation was discussed but hasn't been implemented.

## Run from the neural_net directory

The development environment used Python 3.12.16, NumPy 1.26.4 and Matplotlib 3.10.6. For a Unix-like shell:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 matplotlib==3.10.6
python -c 'from show_mnist import load_data; print({k: (x.shape, y.shape) for k, (x, y) in load_data().items()})'
python show_mnist.py --split test --digit 3
```

The viewer needs a graphical session. Use left/right to page, r for a random page, digits to filter, a to clear, t to switch splits and q to quit.

**Import warning.** In the current checkout, importing `simple_neural_net` executes the examples and trains both networks. An earlier version had a main guard, but it is absent at this snapshot. To make the class safe to import, put the examples starting at `nn = NeuralNetwork([2,3,3,1], ...)` under `if __name__ == "__main__":`. The data helpers are already safe to import.

Run `python -u simple_neural_net.py` only when ready for the full sequence:

1. A verbose 2–3–3–1 prediction, then 100,000 full-batch XOR epochs on ten examples with repeats. The full-batch branch currently prints no epoch costs, so this can look idle.
2. A fresh 784–30–10 sigmoid network trained on MNIST for **1,000 epochs**, learning rate 0.1, batch size 100. It prints the cost every epoch starting at epoch 0.
3. Evaluation on 10,000 test images. The script prints accuracy and macro precision. It does not save model parameters. Restarting trains from scratch.

## Data and modules

- `show_mnist.py` resolves `data/mnist.pkl.gz` relative to its own file. The dataset is tracked in Git. Only load trusted pickle files. Matplotlib is imported on demand.
- `__init__.py` exports `load_data`, `get_data`, `plot_single_image` and `Viewer`. From the repository root use `from neural_net import load_data`. From this folder use `from show_mnist import load_data`.
- `load_data()` returns a dictionary. Use `data["train"]`, `data["valid"]` and `data["test"]`, each an (images, labels) pair with 50,000, 10,000 and 10,000 examples respectively. Images have shape (N, 784), labels (N,). Unpacking the dictionary itself yields keys.
- `get_data(data, 0, set="train")` returns a 28 × 28 image and a label for display. For prediction use `image[:, None]` on a flat row. For a displayed image use `image.reshape(784, 1)`.

## How the network works

Layer 0 holds the input. Dictionaries index weights and biases by receiving layer starting at 1. In W[l], rows receive and columns send. For the notes' 2–3–3–1 example:

| Layer | W | b | A for one example |
|---|---|---|---|
| 0 | — | — | 2 × 1 |
| 1 | 3 × 2 | 3 × 1 | 3 × 1 |
| 2 | 3 × 3 | 3 × 1 | 3 × 1 |
| 3 | 1 × 3 | 1 × 1 | 1 × 1 |

There are 18 weights and 7 biases. The highlighted connection from input 1 to hidden neuron 2 is `net.weights[1][1, 0]` because NumPy indexes matrix entries from zero.

- `initialize()` uses `np.random.randn(n_out, n_in)` and zero column biases. No scaling or fixed seed in the script.
- `feed_forward(x)` returns dictionaries A and Z. A[0] = x, Z[l] = W[l] @ A[l-1] + b[l], A[l] = sigmoid(Z[l]). `predict(x)` returns the last column of activations for that example. Use `.argmax()` to choose a digit.
- `compute_gradients()` backpropagates half squared error. The output delta is (prediction − target) times the sigmoid derivative. Hidden deltas use the transpose of the next weight matrix. Although the constructor takes an activation callable, backpropagation assumes sigmoid.
- `fit()` accepts XOR-style (input, target) pairs or a tuple of MNIST arrays. It reshapes images into columns and one-hot encodes digit labels as 10 × 1 targets. It updates the network in place.
- Omit `batch_size` for one update per epoch. A positive integer shuffles a private list of pairs without replacement each epoch. Every example is used once. The final partial batch uses its actual size. Batch size 100 gives 500 updates per MNIST epoch.
- `_update_batch()` still loops over individual examples. It sums gradients and subtracts the learning rate times their average. Reported epoch cost sums squared errors during training and divides by twice the number of examples. With mini-batches the weights change during that calculation.
- Accuracy is the fraction of correct predictions. Macro precision averages the ten per-digit ratios of correct predictions to predictions of that digit. A digit never predicted contributes zero. The validation split is loaded but unused. Use validation for tuning and reserve the test split for final comparisons.

## Measurements and next experiment

Earlier isolated runs used seed 42 immediately before creating the MNIST network, learning rate 0.1 and one epoch. Full-batch accuracy was 11.63% (1,163/10,000) and macro precision was 5.81%. Mini-batch size 100 reached 18.85% accuracy (1,885/10,000). A timed mini-batch epoch took 5.71 seconds on the original machine. These are one-epoch reference runs.

The user later reported approximately **80% test accuracy and 72% macro precision** on MNIST. The epoch count and seed for this result are unconfirmed. The current 1,000-epoch setting alone does not establish which run produced it. Inspect the confusion matrix and per-digit prediction counts to understand the gap.

The likely next step is vectorisation. Keep one example per column, so a batch of m inputs has shape (784, m). Allow multiple columns in the forward pass, broadcast biases and keep each delta column separate. Compute summed gradients as `delta @ A_prev.T` and `delta.sum(axis=1, keepdims=True)`. Divide by m exactly once when updating. Compare against the existing loop using identical initial weights and the same examples, including a short last batch. Check both weights and biases with `np.testing.assert_allclose` before timing. Keep the single-example path usable for prediction.

## Notes and blog

Open `blog/index.html` locally for the most complete article. It combines Calina's layout with the original diagram, mathematical notation and highlighted Python examples. Keep the CSS, logo, SVG and copy script alongside it. The article focuses on forward propagation and its code snippets are static. The training code has evolved separately.

`blog/neural-net-notes.tex` and `blog/neural-net-notes.pdf` are the original one-page mathematical reference. The PDF does not contain the later HTML article. The blog is a local copy and has not been published to Calina.
