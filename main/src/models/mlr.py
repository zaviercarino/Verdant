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
    
MLR = MultipleLinearRegression(np.array([-0.02, 0.005, 1.0, 12.0]), -0.22)
print(MLR.predict(X))
print(MLR.calculate_mse(X, Y))
print(MLR.calculate_bias_gradient(X, Y))
print(MLR.calculate_weight_gradients(X, Y))
