import numpy as np
import matplotlib.pyplot as plt

x = np.array([1, 2, 3, 4, 5])
y = np.array([3, 5, 7, 9, 11])

class CustomLinearRegression:
    
    def __init__(self, weight, bias):
        self.weight = weight
        self.bias = bias

    def predict(self, x):
        return self.weight*x + self.bias 

    def calculate_loss(self, x, y):
        predictions = self.predict(x)
        subtracted_value = y - predictions

        return (sum(subtracted_value**2))/len(y)

    def calculate_gradient(self, x, y):
        predictions = self.predict(x)
        errors = predictions - y
        weighted_errors = errors * x
        gradient = 2 * np.mean(weighted_errors)
        return gradient

    def calculate_bias_gradient(self, x, y):
        predictions = self.predict(x)
        errors = predictions - y
        return (sum(errors) / len(errors)) * 2

    def train_step(self, x, y, learning_rate):
        weight_gradient = self.calculate_gradient(x, y)
        bias_gradient = self.calculate_bias_gradient(x, y)
        self.weight -= weight_gradient * learning_rate
        self.bias -= bias_gradient * learning_rate

    def fit(self, x, y, learning_rate, epochs):
        loss_history = []
        for i in range(epochs):
            self.train_step(x, y, learning_rate)
            loss_history.append(self.calculate_loss(x, y))
        return loss_history

learning_rates = [0.001, 0.01, 0.03, 0.1]

for rate in learning_rates:
    model = CustomLinearRegression(0, 0)

    history = model.fit(x, y, rate, 100)

    print("Weight:", model.weight)
    print("Bias:", model.bias)
    print("Loss:", model.calculate_loss(x, y))
    print("Predictions:", model.predict(x))

    plt.plot(history)
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("Model Training Loss")
    plt.show()