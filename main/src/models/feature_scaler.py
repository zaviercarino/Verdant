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
        self.means = np.mean(x, axis=0)
        self.stds = np.std(x, axis=0)
        self.stds[self.stds == 0] = 1

    def transform(self, x):
        return (x - self.means)/self.stds

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)

if __name__ == "__main__":
    scaler = StandardScaler()

    split_index = int(len(X) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)