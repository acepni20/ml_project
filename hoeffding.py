import math
import numpy as np
import matplotlib.pyplot as plt

# ---------- Hoeffding yardımcıları ----------

def hoeffding_calculate_n(delta: float, epsilon: float, K: int = 1, M: int = 1) -> int:
    """n >= (1/(2ε^2)) * ln(2KM/δ)"""
    numer = math.log(2 * K * M / delta)
    denom = 2 * (epsilon ** 2)
    return math.ceil(numer / denom)

def hoeffding_calculate_epsilon(n: int, delta: float) -> float:
    """ε(n, δ) = sqrt( ln(2/δ) / (2n) )"""
    return math.sqrt(math.log(2 / delta) / (2 * n))

def regression_to_classification(y_true: np.ndarray, y_pred: np.ndarray, eta: float) -> np.ndarray:
    """|y_true - y_pred| <= eta ise 1 (valid), aksi 0."""
    y_true = y_true.reshape(-1, 1)
    y_pred = y_pred.reshape(-1, 1)
    errors = np.abs(y_true - y_pred)
    return (errors <= eta).astype(int)

def trial_valid_rate(y_true: np.ndarray, y_pred: np.ndarray, n: int, eta: float, rng: np.random.Generator) -> float:
    idx = rng.integers(0, y_true.shape[0], size=n, endpoint=False)
    errs = np.abs(y_true[idx] - y_pred[idx])
    return float((errs <= eta).mean())

def repeat_rates(y_true: np.ndarray, y_pred: np.ndarray, n: int, eta: float, n_trials: int, rng: np.random.Generator) -> np.ndarray:
    return np.array([trial_valid_rate(y_true, y_pred, n, eta, rng) for _ in range(n_trials)])

def breach_rate(rates: np.ndarray, center: float, epsilon: float) -> float:
    """|p̂ - μ̂| > ε ihlal oranı."""
    return float(np.mean(np.abs(rates - center) > epsilon))

# ---------- Plot ----------

def plot_hoeffding_panel(xs, rates_small, rates_large, mu_hat, epsilon_small, epsilon_large,
                         n_small, n_large, n_trials, eta, delta, title_prefix=""):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(xs, rates_small, s=15, c="tab:red", alpha=0.6, label=f"Valid oranı, n={n_small}")
    ax.scatter(xs, rates_large, s=15, c="purple",  alpha=0.6, label=f"Valid oranı, n={n_large}")
    ax.axhline(mu_hat, color="tab:green", ls="--", lw=1.6, label=f"μ̂ ≈ {mu_hat:.4f}")
    ax.fill_between(xs, mu_hat - epsilon_small, mu_hat + epsilon_small,
                    color="gold", alpha=0.25, label=f"Hoeffding band (n={n_small}, ε={epsilon_small:.3f})")
    ax.fill_between(xs, mu_hat - epsilon_large, mu_hat + epsilon_large,
                    color="gray", alpha=0.25, label=f"Hoeffding band (n={n_large}, ε={epsilon_large:.3f})")
    ax.set_ylabel("Valid oranı (p̂)")
    title_core = f"Valid oranları ve Hoeffding Bandları (eta={eta}, δ={delta})\nP(|μ̂ - μ| > ε) ≤ 2exp(-2nε²)"
    ax.set_title(f"{title_prefix}\n{title_core}" if title_prefix else title_core)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
