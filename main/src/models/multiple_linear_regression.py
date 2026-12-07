import numpy as np

X = np.array([
    [1, 2],
    [3, 1],
    [2, 5],
    [4, 3],
    [5, 4]
])

y = np.array([9, 10, 20, 18, 23])

class MultipleLinearRegression:

    def __init__(self, weights, bias):
        self.weights = weights
        self.bias = bias

    def predict(self, x):
        return x @ self.weights + self.bias

    def calculate_loss(self, x, y):
            predictions = self.predict(x)
            subtracted_value = y - predictions
    
            return (sum(subtracted_value**2))/len(y)
    
    def calculate_gradient(self, x, y):
            predictions = self.predict(x)
            errors = predictions - y
            weighted_errors = errors @ x
            gradient = (2 * weighted_errors)/len(y)
            return gradient

    def calculate_bias_gradient(self, x, y):
            predictions = self.predict(x)
            errors = predictions - y
            return (sum(errors) / len(errors)) * 2

    def train_step(self, x, y, learning_rate):
            weight_gradient = self.calculate_gradient(x, y)
            bias_gradient = self.calculate_bias_gradient(x, y)
            self.weights -= weight_gradient * learning_rate
            self.bias -= bias_gradient * learning_rate
    
    def fit(self, x, y, learning_rate, epochs):
        loss_history = []
        for _ in range(epochs):
            self.train_step(x, y, learning_rate)
            loss_history.append(self.calculate_loss(x, y))
        return loss_history

if __name__ == "__main__":
    model = MultipleLinearRegression(np.array([2.0, 3.0]), 1.0)
    
    history = model.fit(X, y, 0.01, 5000)
    
    print(model.weights)
    print(model.bias)
    print(model.calculate_loss(X, y))