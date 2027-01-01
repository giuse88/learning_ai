import numpy as np
from abc import ABC, abstractmethod
from typing import List

if __package__:
    from .show_mnist import load_data
else:
    from show_mnist import load_data


class Sigmoid:
    @staticmethod
    def activation(z):
        z = np.asarray(z, dtype=float)
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-z))

    @staticmethod
    def derivative(z):
        a = Sigmoid.activation(z)
        return a * (1 - a)


def shape_to_str(x):
    return f"{x[0]}x{x[1]}"


class Cost(ABC):
    @staticmethod
    @abstractmethod
    def cost(a, y) -> float:
        """Return the total loss over the supplied examples."""

    @staticmethod
    @abstractmethod
    def derivative(a, y) -> np.ndarray:
        """Return the derivative of the loss with respect to a."""


class QuadraticCost(Cost):
    """Sum the half squared losses across example columns without averaging."""

    @staticmethod
    def cost(a, y):
        return 0.5 * np.sum((a - y) ** 2)

    @staticmethod
    def derivative(a, y):
        return a - y


class CrossEntropyCost(Cost):
    """Binary cross-entropy summed over independent probabilities and examples."""

    @staticmethod
    def cost(a, y):
        a = np.asarray(a, dtype=float)
        y = np.asarray(y, dtype=float)
        # A confidently wrong prediction has infinite loss. Skip zero-weight terms.
        with np.errstate(divide="ignore"):
            log_a = np.log(a, where=y != 0, out=np.zeros_like(a))
            log_b = np.log1p(-a, where=y != 1, out=np.zeros_like(a))
        return float(-np.sum(y * log_a + (1 - y) * log_b))

    @staticmethod
    def derivative(a, y):
        """Compute dC/da, skipping terms whose target coefficient is zero."""
        a, y = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(y, dtype=float))
        with np.errstate(divide="ignore"):
            negative = np.divide(1 - y, 1 - a, where=y != 1, out=np.zeros_like(a))
            positive = np.divide(y, a, where=y != 0, out=np.zeros_like(a))
        return negative - positive


class NeuralNetwork:

    def __init__(self, sizes: List[int], activation, cost_function: type[Cost] = QuadraticCost):
        self.layers = len(sizes)
        self.activation = activation
        self.cost_function: type[Cost] = cost_function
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

        if input.ndim != 2 or input.shape[0] != self.sizes[0] or input.shape[1] == 0:
            raise ValueError(f"Invalid Input {input}")

        A = {0:input}
        Z = {}
        for layer in range(1, self.layers):

            Z[layer] = self.weights[layer] @ A[layer-1] + self.biases[layer]
            A[layer] = self.activation.activation(Z[layer])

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
        error = self.cost_function.derivative(A[L], y)
        if not np.all(np.isfinite(error)):
            raise FloatingPointError("Non-finite loss derivative at the output activation")
        delta[L] = error * self.activation.derivative(Z[L])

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
            delta[l] = (self.weights[l+1].T @ delta[l+1]) * self.activation.derivative(Z[l])
            dW[l] = delta[l] @ A[l-1].T
            db[l] = delta[l]

        return dW, db

    def evaluate(self, dataset):
        """Return mean loss and accuracy (0 to 1) at current weights."""
        examples, _ = self._prepare_training_data(dataset, None)
        total_cost = 0.0
        correct = 0
        # Evaluate columns together without changing the training batch size.
        for start in range(0, len(examples), 1024):
            inputs, targets = zip(*examples[start:start + 1024])
            predictions = self.predict(np.hstack(inputs))
            targets = np.hstack(targets)
            total_cost += self.cost_function.cost(predictions, targets)
            if self.sizes[-1] == 1:
                correct += np.count_nonzero((predictions >= 0.5) == targets)
            else:
                correct += np.count_nonzero(predictions.argmax(axis=0) == targets.argmax(axis=0))
        return total_cost / len(examples), correct / len(examples)

    def cost(self, dataset):
        return self.evaluate(dataset)[0]

    def accuracy(self, dataset):
        return self.evaluate(dataset)[1]

    def fit(self, training, epochs, training_rate, verbose=False, *, batch_size=None,
            validation=None):
        """Return per-epoch metrics measured after all updates in each epoch.

        Without batch_size, use full-batch descent. Otherwise shuffle each epoch.
        Validation examples are only used for evaluation.
        """
        training, batch_size = self._prepare_training_data(training, batch_size)
        history = {"cost": [], "training_accuracy": []}
        if validation is not None:
            validation, _ = self._prepare_training_data(validation, None)
            history.update(validation_cost=[], validation_accuracy=[])

        for epoch in range(epochs):
            if batch_size is None:
                self._update_batch(training, training_rate, verbose)
            else:
                np.random.shuffle(training)
                for start in range(0, len(training), batch_size):
                    batch = training[start:start + batch_size]
                    self._update_batch(batch, training_rate, verbose)

            cost, accuracy = self.evaluate(training)
            history["cost"].append(cost)
            history["training_accuracy"].append(accuracy)
            message = f"Epoch {epoch + 1}/{epochs} | Cost: {cost:.6f} | Train: {accuracy:.2%}"
            if validation is not None:
                val_cost, val_accuracy = self.evaluate(validation)
                history["validation_cost"].append(val_cost)
                history["validation_accuracy"].append(val_accuracy)
                message += f" | Validation cost: {val_cost:.6f} | Validation: {val_accuracy:.2%}"
            print(message)

        return history

    def _prepare_training_data(self, training, batch_size):
        """Validate fit inputs and prepare reusable (input, target) pairs."""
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

        if len(training) == 0:
            raise ValueError("Training data is empty")

        if batch_size is not None:
            batch_size = int(batch_size)
            training = list(training)  # Shuffle without changing the caller’s data.

        return training, batch_size

    def _update_batch(self, batch, training_rate, verbose):
        """Apply one gradient update."""
        dW = {l: np.zeros_like(w) for l, w in self.weights.items()}
        db = {l: np.zeros_like(b) for l, b in self.biases.items()}

        for data, y in batch:
            A, Z = self.feed_forward(data)
            grad_w, grad_b = self.compute_gradients(A, Z, y, verbose=verbose)
            for l in range(1, self.layers):
                dW[l] += grad_w[l]
                db[l] += grad_b[l]

        for l in range(1, self.layers):
            self.weights[l] -= training_rate * dW[l] / len(batch)
            self.biases[l] -= training_rate * db[l] / len(batch)

    def predict(self, input, verbose=False):
        A, Z = self.feed_forward(input=input, verbose=verbose)
        return A[self.last_layer]


def plot_history(history, title):
    """Plot training and validation metrics after each completed epoch."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, (cost_ax, accuracy_ax) = plt.subplots(
        1, 2, figsize=(11, 4.5), sharex=True, layout="constrained"
    )
    epochs = np.arange(1, len(history["cost"]) + 1)
    marker = "o" if len(epochs) < 15 else None
    for ax, train_key, val_key in (
        (cost_ax, "cost", "validation_cost"),
        (accuracy_ax, "training_accuracy", "validation_accuracy"),
    ):
        ax.plot(epochs, history[train_key], color="#2456a2", label="Training",
                linewidth=2, marker=marker)
        if val_key in history:
            ax.plot(epochs, history[val_key], color="#11645d", label="Validation",
                    linestyle="--", linewidth=2, marker=marker)

    fig.suptitle(title)
    cost_ax.set(title="Cost", ylabel="Mean loss")
    accuracy_ax.set(title="Accuracy", ylabel="Correct predictions")
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (cost_ax, accuracy_ax):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    plt.show()
    return fig


def print_test_report(net, test):
    """Report MNIST accuracy, macro averages and per-digit results."""
    print(f"\n{net.cost_function.__name__} test results")
    images, labels = test
    predictions = np.array([net.predict(image[:, None]).argmax() for image in images])
    correct = predictions == labels
    print(f"Test accuracy: {correct.mean():.2%} ({correct.sum()}/{len(labels)})")

    # Average precision across digits, counting never-predicted digits as zero.
    predicted = np.bincount(predictions, minlength=10)
    true_positives = np.bincount(predictions[correct], minlength=10)
    precision = np.divide(true_positives, predicted, out=np.zeros(10), where=predicted > 0)
    print(f"Test precision (macro): {precision.mean():.2%}")

    actual = np.bincount(labels, minlength=10)
    recall = np.divide(true_positives, actual, out=np.zeros(10), where=actual > 0)
    print(f"Test recall (macro): {recall.mean():.2%}")
    print("\nDigit  Actual  Predicted  Correct  Precision   Recall")
    for digit in range(10):
        print(f"{digit:5d}  {actual[digit]:6d}  {predicted[digit]:9d}  "
              f"{true_positives[digit]:7d}  {precision[digit]:9.2%}  {recall[digit]:7.2%}")


nn = NeuralNetwork([2,3,3,1], activation=Sigmoid)
nn.predict(np.array([[1],[1]]), verbose=True)
x = np.array([[1],[1]])
w = nn.get_weights(1)
b = nn.get_biases(1)
Sigmoid.activation(w @ x + b)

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

nn.fit(training_set, 10, 0.1)
print(b0, nn.predict(np.array([[0],[0]]), verbose=False))
print(b1, nn.predict(np.array([[0],[1]]), verbose=False))

# MNIST
data = load_data()
train, validation, test = data["train"], data["valid"], data["test"]

EPOCH = 100
NET = [784, 30, 10]

net = NeuralNetwork(NET, activation=Sigmoid, cost_function=QuadraticCost)
history_quadratic = net.fit(
    train,
    epochs=EPOCH,
    training_rate=1.0,
    batch_size=100,
    validation=validation
)

plot_history(history_quadratic, "QuadraticCost")
print_test_report(net, test)

net = NeuralNetwork(NET, activation=Sigmoid, cost_function=CrossEntropyCost)
history_cross = net.fit(
    train,
    epochs=EPOCH,
    training_rate=1.0,
    batch_size=100,
    validation=validation
)
plot_history(history_cross, "CrossEntropyCost")
print_test_report(net, test)
