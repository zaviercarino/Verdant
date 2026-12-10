import numpy as np

X = np.array([
    [22, 60, 75, 0],
    [22, 65, 74, 0],
    [26, 55, 73, 1]
])

Y = np.array([74.5, 73.6, 84.4])

class MultipleLinearRegression:

    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def predict(self, x):
        return np.sum(x * self.weights, axis=1) + self.bias

    def calculate_mse(self, x, y):
        predictions = self.predict(x)
        return np.mean(((y - predictions)**2)) 

    def calculate_bias_gradient(self, x, y):
        errors = self.predict(x) - y
        return np.mean(errors) * 2

    def calculate_weight_gradients(self, x, y):
        errors = self.predict(x) - y
        weighted_errors = errors.reshape(-1, 1) * x
        return np.mean(weighted_errors, axis=0) * 2

    def train_step(self, x, y, learning_rate):
        weight_gradient = self.calculate_weight_gradients(x, y)
        bias_gradient = self.calculate_bias_gradient(x, y)
        self.weights -= weight_gradient * learning_rate
        self.bias -= bias_gradient * learning_rate

    def fit(self, x, y, learning_rate, epochs):
        loss_history = []
        for i in range(epochs):
            self.train_step(x, y, learning_rate)
            loss_history.append(self.calculate_mse(x, y))
        return loss_history

MLR = MultipleLinearRegression(np.array([-0.02, 0.005, 1.0, 12.0]), -0.22)
print("Initial MSE:", MLR.calculate_mse(X, Y))

history = MLR.fit(X, Y, 0.00005, 1000)

print("Final MSE:", MLR.calculate_mse(X, Y))
print("Final weights:", MLR.weights)
print("Final bias:", MLR.bias)
print("History length:", len(history))