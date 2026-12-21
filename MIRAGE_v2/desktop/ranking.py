import numpy as np
def features(seq):
    x = np.asarray(seq, dtype=float)
    d = np.abs(np.diff(x))
    return np.array([np.mean(d <= 2), np.mean(d >= 5), np.mean(d == 0),
                     (x.max() - x.min()) / 12.0, len(set(x.astype(int))) / 12.0,
                     (np.mean(np.abs(np.diff(d))) if len(d)>1 else 0.) / 12.0], dtype=float)


def fit_weights(diffs, labels, l2=0.2):
    X = np.asarray(diffs, dtype=float)
    y = np.asarray(labels, dtype=float)
    w = np.zeros(X.shape[1])
    eye = np.eye(X.shape[1])
    for _ in range(80):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        grad = X.T @ (y - p) - l2 * w
        H = (X * (p * (1 - p))[:, None]).T @ X + l2 * eye
        step = np.linalg.solve(H + 1e-8 * eye, grad)
        w += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


