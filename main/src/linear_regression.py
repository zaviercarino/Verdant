import numpy as np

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

model = CustomLinearRegression(2, 1)
print(model.predict(x))
print(model.calculate_loss(x, y))
print(model.calculate_gradient(x))