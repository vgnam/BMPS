"""Policy classes searched by the LLM.

Every policy exposes a flat parameter vector through ``get_parameters`` and
``set_parameters``, so that the optimizer never depends on its structure.
"""

import numpy as np

PARAM_LOW, PARAM_HIGH = -6.0, 6.0


class LinearPolicy:
    """a = s W + b, followed by argmax when the action space is discrete."""

    def __init__(self, state_dim, action_dim, discrete_actions, rng):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.discrete_actions = discrete_actions
        self.rng = rng
        self.initialize()

    @property
    def num_parameters(self):
        return (self.state_dim + 1) * self.action_dim

    def initialize(self):
        """Draw all parameters from N(0, 3^2), rounded to one decimal place."""
        weight = self.rng.normal(0.0, 3.0, size=(self.state_dim, self.action_dim))
        bias = self.rng.normal(0.0, 3.0, size=(1, self.action_dim))
        self.weight = np.round(weight, 1)
        self.bias = np.round(bias, 1)

    def act(self, state):
        output = (state.reshape(1, -1) @ self.weight + self.bias)[0]
        return np.argmax(output) if self.discrete_actions else output

    def get_parameters(self):
        return np.concatenate((self.weight, self.bias)).reshape(-1)

    def set_parameters(self, parameters):
        matrix = np.array(parameters).reshape(self.state_dim + 1, self.action_dim)
        self.weight = matrix[:-1]
        self.bias = matrix[-1:]


class MLPPolicy:
    """Fully connected tanh network, for latent-subspace search."""

    def __init__(self, state_dim, action_dim, discrete_actions, rng, hidden_sizes):
        self.discrete_actions = discrete_actions
        self.rng = rng
        self.layer_sizes = (state_dim, *hidden_sizes, action_dim)
        self.initialize()

    @property
    def _layers(self):
        return list(zip(self.layer_sizes[:-1], self.layer_sizes[1:]))

    @property
    def num_parameters(self):
        return sum((fan_in + 1) * fan_out for fan_in, fan_out in self._layers)

    def initialize(self):
        """Xavier-uniform weights and zero biases, so that tanh is not saturated."""
        self.weights = []
        self.biases = []
        for fan_in, fan_out in self._layers:
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(self.rng.uniform(-limit, limit, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    def act(self, state):
        values = state.reshape(1, -1)
        for weight, bias in zip(self.weights, self.biases):
            values = np.tanh(values @ weight + bias)
        output = values[0]
        return np.argmax(output) if self.discrete_actions else output

    def get_parameters(self):
        return np.concatenate(
            [
                part.reshape(-1)
                for layer in zip(self.weights, self.biases)
                for part in layer
            ]
        )

    def set_parameters(self, parameters):
        parameters = np.array(parameters, dtype=float).reshape(-1)
        if parameters.size != self.num_parameters:
            raise ValueError(
                f"Expected {self.num_parameters} parameters, got {parameters.size}"
            )
        self.weights = []
        self.biases = []
        offset = 0
        for fan_in, fan_out in self._layers:
            weight_end = offset + fan_in * fan_out
            bias_end = weight_end + fan_out
            self.weights.append(parameters[offset:weight_end].reshape(fan_in, fan_out))
            self.biases.append(parameters[weight_end:bias_end].reshape(1, fan_out))
            offset = bias_end


class TabularPolicy:
    """One action index per discrete state."""

    def __init__(self, num_states, num_actions, rng):
        self.num_parameters = num_states
        self.num_actions = num_actions
        self.rng = rng
        self.initialize()

    def initialize(self):
        self.table = self.rng.integers(self.num_actions, size=self.num_parameters)

    def act(self, state):
        return int(self.table[state])

    def get_parameters(self):
        return self.table.copy()

    def set_parameters(self, parameters):
        """Map each value to the nearest valid action."""
        actions = np.round(np.asarray(parameters, dtype=float))
        self.table = np.clip(actions, 0, self.num_actions - 1).astype(int)


class RandomSubspace:
    """Low-dimensional search space for policies with many parameters.

    An orthonormal matrix A in R^(D x d) maps a latent update z in R^d to

        theta = clip(theta_anchor + scale * A z, -6, 6).
    """

    def __init__(self, full_dim, latent_dim, seed=0, scale=1.0):
        self.full_dim = full_dim
        self.latent_dim = min(latent_dim, full_dim)
        self.seed = seed
        self.scale = scale
        self.refresh()

    def refresh(self):
        """Draw a new matrix A from the next seed."""
        gaussian = np.random.default_rng(self.seed).normal(
            size=(self.full_dim, self.latent_dim)
        )
        self.matrix, _ = np.linalg.qr(gaussian)
        self.seed += 1

    def decode(self, anchor, latent):
        return np.clip(
            anchor + self.scale * (self.matrix @ latent), PARAM_LOW, PARAM_HIGH
        )

    def encode(self, reference, target):
        """Least-squares latent coordinates of ``target - reference``."""
        return self.matrix.T @ (target - reference) / self.scale
