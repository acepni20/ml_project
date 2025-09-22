import numpy as np

def mape_manual(y_true, y_pred, eps: float = 1e-8):
    """|y_true| tabanlı MAPE (0 bölmeyi önlemek için eps)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))

def smape(y_true, y_pred, eps=1e-8):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return np.mean(np.abs(y_true - y_pred) / (denom + eps))
def mae(y_true, y_pred):
    """Mean Absolute Error - kontrol sistemleri için ideal metrik."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs(y_true - y_pred))

def max_ae(y_true, y_pred):
    """Maximum Absolute Error - en kötü durum hatası."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.max(np.abs(y_true - y_pred))
