import numpy as np

def mape_manual(y_true, y_pred, eps: float = 1e-2):
    """|y_true| tabanlı MAPE (0 bölmeyi önlemek için eps). 
    Rosenbrock için eps artırıldı çünkü global minimum 0."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))

def rmse(y_true, y_pred):
    """Root Mean Square Error - MAPE'ye alternatif."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))

def mae(y_true, y_pred):
    """Mean Absolute Error - robust metric."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))

def smape(y_true, y_pred):
    """Symmetric MAPE - daha dengeli alternatif."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(np.abs(y_true - y_pred) / (denominator + 1e-8))
