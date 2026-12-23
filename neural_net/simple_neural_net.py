import numpy as np
from typing import List, Callable


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return 1.0/(1.0 + np.exp(-z))

def shape_to_str(x):
    return f"{x[0]}x{x[1]}"

class NeuralNetwork:

    def __init__(self, sizes: List[int], activation: Callable):
        self.layers = len(sizes)
        self.activation = activation
        self.hidden_layers = self.layers - 2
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

        return A[self.layers-1] 

    def fit(self, training, epochs, training_rate):
        
        for epoch in range(epochs):
            loss = 0
            for data, y in training:
                prediction = self.feed_forward(data)
                loss += 1/(2*len(training)) * (y - prediction)**2

            gradients = compute_gradients(loss)
            #update_parameters(gradients, learning_rate)

# 
nn = NeuralNetwork([2,3,3,1], activation=sigmoid)
nn.feed_forward(np.array([[1],[1]]), verbose=True)
x = np.array([[1],[1]])
w = nn.get_weights(1) 
b = nn.get_biases(1)
sigmoid(w @ x + b)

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

x = nn.feed_forward(training_set[0][0])
y = training_set[0][1]
loss = y-x

