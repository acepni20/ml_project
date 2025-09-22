import numpy as np

def mape_manual(y_true, y_pred, eps: float = 1e-8):
    """|y_true| tabanlı MAPE (0 bölmeyi önlemek için eps)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))

def smape(y_true, y_pred, eps=1e-8):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return np.mean(np.abs(y_true - y_pred) / (denom + eps))

def max_absolute_error(y_true, y_pred):
    """Calculate maximum absolute error between true and predicted values."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.max(np.abs(y_true - y_pred))

def rmse(y_true, y_pred):
    """Calculate Root Mean Square Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mean_absolute_error(y_true, y_pred):
    """Calculate Mean Absolute Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))
