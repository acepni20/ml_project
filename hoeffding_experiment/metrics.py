import numpy as np

def mape_manual(y_true, y_pred, eps: float = 1e-8):
    """|y_true| tabanlı MAPE (0 bölmeyi önlemek için eps)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))
