"""
Support Vector Machine from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - standardize_features
import numpy as np
def standardize_features(x):
    # computing the means
    mu = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std == 0, 1, std)

    return (x - mu[None, :]) / std[None, :]

# Step 2 - initialize_parameters
def initialize_parameters(n_features):
    """Return a dict with 'w' of shape (n_features,) and scalar 'b'."""
    # TODO: create starting weights and bias for a linear SVM
    return {
        "w": np.random.randn(n_features) * 0.0000000001,
        "b": float(np.random.randn(1)[0] * 0.0000000001),
    }

# Step 3 - compute_scores
import numpy as np

def compute_scores(x, params):
    """Return raw linear scores x @ w + b, shape (n_samples,)."""
    w = params["w"]
    b = params["b"]

    return x @ w + b

# Step 4 - predict_from_scores
import numpy as np

def predict_from_scores(scores):
    # TODO: convert a 1-D array of raw scores into +1 / -1 class predictions.
    return np.where(scores >= 0, 1, -1)

# Step 5 - hinge_loss_example
def hinge_loss_example(score, y):
    # TODO: return the hinge loss for a single example with raw score `score` and label y in {-1, +1}.

    return np.maximum(0, 1 - score * y)

# Step 6 - svm_objective
def svm_objective(x, y, params, reg_lambda):
    # TODO: return mean hinge loss over the dataset plus reg_lambda * (w dot w)
    # computing the scores
    W = params["w"]
    scores = compute_scores(x, params)

    # computing each item loss
    losses = np.array([hinge_loss_example(score, yi) for score, yi in zip(scores, y)])

    return np.mean(losses) + reg_lambda * np.sum(W**2)

# Step 7 - compute_gradients
import numpy as np

def compute_gradients(x, y, params, reg_lambda):
    """Return {'dw': ndarray shape (n_features,), 'db': float} = gradient of svm_objective."""
    # TODO: compute the gradient of the SVM objective wrt params['w'] and params['b'].

    w = params["w"]
    b = params["b"]
    dw = np.zeros_like(w)
    db = 0

    for xi, yi in zip(x, y):
        s = np.dot(xi, w) + b

        if s * yi < 1:
            dw -= yi * xi
            db -= yi
    N = x.shape[0]
    dw /= N
    db /= N

    # regularisation term
    dw += 2 * reg_lambda * w

    return {"dw": dw, "db": db}

# Step 8 - apply_update
def apply_update(params, grads, learning_rate):
    result = {}
    for param in params.keys():
        result[param] = params[param] - learning_rate * grads["d" + param]
    return result

# Step 9 - train_svm
def train_svm(x, y, learning_rate, reg_lambda, n_epochs):
    # TODO: fit a linear SVM by repeatedly updating parameters over n_epochs passes.
    params = initialize_parameters(x.shape[1])
    for _ in range(n_epochs):
        grads = compute_gradients(x, y, params, reg_lambda)
        params = apply_update(params, grads, learning_rate)
    return params

# Step 10 - predict_labels
import numpy as np

def predict_labels(x, params):
    scores = compute_scores(x, params)
    return predict_from_scores(scores)

# Step 11 - accuracy_score
import numpy as np

def accuracy_score(y_pred, y_true):
    return (y_pred == y_true).mean()

