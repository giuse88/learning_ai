import numpy as np
from typing import List, Callable

if __package__:
    from .show_mnist import load_data
else:
    from show_mnist import load_data

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0/(1.0 + np.exp(-z))

def sigmoid_derivative(z):
    return sigmoid(z)*(1-sigmoid(z))

def shape_to_str(x):
    return f"{x[0]}x{x[1]}"


class NeuralNetwork:

    def __init__(self, sizes: List[int], activation: Callable):
        self.layers = len(sizes)
        self.activation = activation
        self.hidden_layers = self.layers - 2
        self.last_layer = self.layers - 1
        self.sizes = sizes
        self.initialize()

    def initialize(self):
        """Index parameters by destination layer, starting at 1."""
        self.weights = {}
        self.biases = {}
        for layer in range(1, self.layers):
            n_in = self.sizes[layer - 1]
            n_out = self.sizes[layer]
            self.weights[layer] = np.random.randn(n_out, n_in)
            self.biases[layer] = np.zeros((n_out, 1))

    def __str__(self):
        lines = [" -> ".join(map(str, self.sizes)), f"Input: a[0] ({self.sizes[0]}, 1)"]
        for layer in range(1, self.layers):
            lines.append(
                f"Layer {layer}: W[{layer}] {shape_to_str(self.weights[layer].shape)}, "
                f"b[{layer}] {shape_to_str(self.biases[layer].shape)}, "
                f"a[{layer}] {self.sizes[layer]}x1"
            )
        return "\n".join(lines)

    def get_weights(self, level):
        return self.weights[level]

    def get_biases(self, level):
        return self.biases[level]

    def feed_forward(self, input, verbose=False):

        input  = np.asarray(input, dtype=float)

        if input.shape != (self.sizes[0], 1):
            raise ValueError(f"Invalid Input {input}")

        A = {0:input}
        Z = {}
        for layer in range(1, self.layers):

            Z[layer] = self.weights[layer] @ A[layer-1] + self.biases[layer]
            A[layer] = self.activation(Z[layer])

            if A[layer].shape != Z[layer].shape:
                raise ValueError("The activation must preserve the column shape.")

            if verbose:
                print(f"Layer {layer}\nz =\n{Z[layer]}\na =\n{A[layer]}\n")

        return A, Z


    def compute_gradients(self, A, Z, y, verbose=False):

        dW = {}
        db = {}
        delta = {}

        # Output layer
        L = self.last_layer
        error = (A[L] - y)
        # delta 
        delta[L] = error * sigmoid_derivative(Z[L])

        # derivative of the weights
        dW[L] = delta[L] @ A[L-1].T

        # derivative of the biases
        db[L] = delta[L]

        if verbose:
            print(f"Calculated last layer {self.last_layer}...")

        # going backwards in the hidden_layers
        for l in range(self.last_layer-1,  0, -1):
            if verbose:
                print(f"Processing layer {l}...")
            delta[l] = ( self.weights[l+1].T @ delta[l+1]) * sigmoid_derivative(Z[l])
            dW[l] = delta[l] @ A[l-1].T
            db[l] = delta[l]

        return dW, db

    def fit(self, training, epochs, training_rate, verbose=False, *, batch_size=None):
        """Train on (input, target) examples or an (images, labels) array pair.

        By default use one full batch. A positive batch_size shuffles examples
        without replacement each epoch and keeps the final partial batch.
        """
        if batch_size is not None and (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, (int, np.integer))
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer or None")

        if (isinstance(training, tuple) and len(training) == 2
                and all(isinstance(item, np.ndarray) for item in training)):
            images, labels = training
            if images.ndim != 2 or images.shape[1] != self.sizes[0]:
                raise ValueError(f"Expected images of shape (n, {self.sizes[0]})")
            if labels.shape != (len(images),):
                raise ValueError("Expected one label per image")

            outputs = self.sizes[-1]
            if outputs > 1:
                if (not np.issubdtype(labels.dtype, np.integer)
                        or np.any(labels < 0) or np.any(labels >= outputs)):
                    raise ValueError(f"Expected integer labels from 0 to {outputs - 1}")
                labels = np.eye(outputs)[labels]

            # Keep the pairs reusable across epochs. Adding an axis shares image data.
            training = list(zip(images[:, :, None], labels.reshape(len(images), outputs, 1)))

        n = len(training)
        if not n:
            raise ValueError("Training data is empty")

        if batch_size is not None:
            batch_size = int(batch_size)
            training = list(training)  # Shuffle a private copy, keeping inputs and targets paired.

        for epoch in range(epochs):
            if batch_size is None:
                loss = self._update_batch(training, training_rate, verbose)
            else:
                np.random.shuffle(training)
                loss = 0.0
                for start in range(0, n, batch_size):
                    batch = training[start:start + batch_size]
                    loss += self._update_batch(batch, training_rate, verbose)
                print(f"Epoch {epoch}, Cost: {loss / (2 * n):.6f}")

    def _update_batch(self, batch, training_rate, verbose):
        """Apply one gradient update and return the sum of squared errors."""
        loss = 0.0
        dW = {l: np.zeros_like(w) for l, w in self.weights.items()}
        db = {l: np.zeros_like(b) for l, b in self.biases.items()}

        for data, y in batch:
            A, Z = self.feed_forward(data)
            loss += np.sum((y - A[self.last_layer]) ** 2)
            grad_w, grad_b = self.compute_gradients(A, Z, y, verbose=verbose)
            for l in range(1, self.layers):
                dW[l] += grad_w[l]
                db[l] += grad_b[l]

        for l in range(1, self.layers):
            self.weights[l] -= training_rate * dW[l] / len(batch)
            self.biases[l] -= training_rate * db[l] / len(batch)
        return loss

    def predict(self, input, verbose=False):
        A, Z = self.feed_forward(input=input, verbose=verbose)
        return A[self.last_layer]


nn = NeuralNetwork([2,3,3,1], activation=sigmoid)
nn.predict(np.array([[1],[1]]), verbose=True)
x = np.array([[1],[1]])
w = nn.get_weights(1) 
b = nn.get_biases(1)
sigmoid(w @ x + b)

b0 = nn.predict(np.array([[0],[0]]), verbose=False)
b1 = nn.predict(np.array([[0],[1]]), verbose=False)


# XOR
training_set = (
    ([[1], [1]], [[0]]),
    ([[1], [0]], [[1]]),
    ([[0], [1]], [[1]]),
    ([[0], [0]], [[0]]),
    ([[1], [1]], [[0]]),
    ([[0], [1]], [[1]]),
    ([[1], [0]], [[1]]),
    ([[0], [0]], [[0]]),
    ([[1], [0]], [[1]]),
    ([[1], [1]], [[0]]),
)

nn.fit(training_set, 100000, 0.1)
print(b0, nn.predict(np.array([[0],[0]]), verbose=False))
print(b1, nn.predict(np.array([[0],[1]]), verbose=False))

# MNIST
data = load_data()
train, validation, test = data["train"], data["valid"], data["test"]

net = NeuralNetwork([784, 30, 10], activation=sigmoid)
net.fit(train, epochs=1000, training_rate=1.0, batch_size=100)

images, labels = test
predictions = np.array([net.predict(image[:, None]).argmax() for image in images])
correct = predictions == labels
print(f"Test accuracy: {correct.mean():.2%} ({correct.sum()}/{len(labels)})")

# Average precision across digits, counting never-predicted digits as zero.
predicted = np.bincount(predictions, minlength=10)
true_positives = np.bincount(predictions[correct], minlength=10)
precision = np.divide(true_positives, predicted, out=np.zeros(10), where=predicted > 0)
print(f"Test precision (macro): {precision.mean():.2%}")
