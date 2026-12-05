import numpy as np

X = np.array([
    [10, 100],
    [20, 200],
    [30, 300]
])

class StandardScaler:

    def __init__(self):
        self.means = None
        self.stds = None

    def fit(self, x):
        # Calculate and store feature means
        # Calculate and store feature standard deviations
        self.means = np.mean(X, axis=0)
        self.stds = np.std(X, axis=0)

    def transform(self, x):
        # Standardize x using the stored statistics
        # Return the standardized array
        return x - self.means

    def fit_transform(self, x):
        # Call fit
        # Call transform and return the result
        fitted = self.fit(x)
        return self.transform(fitted)

scaler = StandardScaler()

scaled_X = scaler.fit_transform(X)

print(scaler.means)
print(scaler.stds)
print(scaled_X)

print(np.mean(scaled_X, axis=0))
print(np.std(scaled_X, axis=0))