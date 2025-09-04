import torch
import gpytorch
import numpy as np
import math
import matplotlib.pyplot as plt
from dataclasses import dataclass

# === Fonksiyonlar ===
def rosenbrock_1D(x):
    return (1 - x[:, 0]) ** 2

def rosenbrock_2D(xy):
    x, y = xy[:, 0], xy[:, 1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def hoeffding_calculate_n(delta: float, epsilon: float, K: int = 1, M: int = 1) -> int:
    numer = math.log(2 * K * M / delta)
    denom = 2 * (epsilon ** 2)
    return math.ceil(numer / denom)

def hoeffding_calculate_epsilon(n: int, delta: float) -> float:
    return math.sqrt(math.log(2 / delta) / (2 * n))

def prepare_data(total_samples=4000, train_size=1800, seed=0):
    np.random.seed(seed)
    x_all = np.random.uniform(-2, 2, (total_samples, 2))  #2D
    #x_all = np.random.uniform(-2, 2, (total_samples, 1))  #1D
    y_all = rosenbrock_2D(x_all).reshape(-1, 1)
    x_train_np = x_all[:train_size]
    y_train_np = y_all[:train_size]
    x_test_np  = x_all[train_size:]
    y_test_np  = y_all[train_size:]
    x_train = torch.tensor(x_train_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    x_test  = torch.tensor(x_test_np, dtype=torch.float32)
    y_test  = torch.tensor(y_test_np, dtype=torch.float32)
    return x_train, y_train, x_test, y_test, x_test_np, y_test_np

class GPRegressionModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y.squeeze(), likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)

def train_gp(model, likelihood, x_train, y_train, epochs=50):
    model.train(); likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for _ in range(epochs):
        optimizer.zero_grad()
        output = model(x_train)
        loss = -mll(output, y_train.squeeze())
        loss.backward()
        optimizer.step()

def predict_gp(model, likelihood, x_test):
    model.eval(); likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        preds = likelihood(model(x_test))
        mean_preds = preds.mean.numpy()
    return mean_preds

def regression_to_classification(y_true, y_pred, eta):
    errors = np.abs(y_true - y_pred.reshape(-1,1))
    valid_flags = (errors <= eta).astype(int)
    return valid_flags

def trial_valid_rate(y_true, y_pred, n, eta, rng):
    idx = rng.integers(0, y_true.shape[0], size=n, endpoint=False)
    errs = np.abs(y_true[idx] - y_pred[idx])
    return (errs <= eta).mean()

def repeat_rates(y_true, y_pred, n, eta, n_trials, rng):
    return np.array([trial_valid_rate(y_true, y_pred, n, eta, rng) for _ in range(n_trials)])

def breach_rate(rates, center, epsilon):
    return float(np.mean(np.abs(rates - center) > epsilon))

def plot_hoeffding_panel(xs, rates_small, rates_large, mu_hat, epsilon_small, epsilon_large, n_small, n_large, n_trials, eta, delta):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(xs, rates_small, s=15, c="tab:red", alpha=0.6, label=f"Valid oranı, n={n_small}")
    ax.scatter(xs, rates_large, s=15, c="purple",  alpha=0.6, label=f"Valid oranı, n={n_large}")
    ax.axhline(mu_hat, color="tab:green", ls="--", lw=1.6, label=f"μ̂ ≈ {mu_hat:.4f}")
    ax.fill_between(xs, 
                    mu_hat - epsilon_small, 
                    mu_hat + epsilon_small,
                    color="gold", alpha=0.25, label=f"Hoeffding band (n={n_small}, ε={epsilon_small:.3f})")
    ax.fill_between(xs, 
                    mu_hat - epsilon_large, 
                    mu_hat + epsilon_large,
                    color="gray", alpha=0.25, label=f"Hoeffding band (n={n_large}, ε={epsilon_large:.3f})")
    ax.set_ylabel("Valid oranı (p̂)")
    ax.set_title(f"Valid oranları ve Hoeffding Bandları (eta={eta}, δ={delta})\nP(|μ̂ - μ| > ε) ≤ 2exp(-2nε²)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

# === Config sınıfı ===
@dataclass
class Config:
    total_samples: int = 4000
    train_size: int = 1800
    eta: float = 0.5
    delta: float = 0.05
    epsilon: float = 0.03
    n_trials: int = 100
    n_small: int = 1000
    n_large: int = 2050
    seed: int = 0

def main(cfg: Config):
    # Parametreler
    total_samples = cfg.total_samples
    train_size = cfg.train_size
    eta = cfg.eta
    delta = cfg.delta
    epsilon = cfg.epsilon
    n_trials = cfg.n_trials
    n_small, n_large = cfg.n_small, cfg.n_large

    # Veri hazırlama
    x_train, y_train, x_test, y_test, x_test_np, y_test_np = prepare_data(total_samples, train_size, seed=cfg.seed)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = GPRegressionModel(x_train, y_train, likelihood)

    # Model eğitimi
    train_gp(model, likelihood, x_train, y_train, epochs=50)

    # Tahmin
    mean_preds = predict_gp(model, likelihood, x_test)

    # Valid/invalid etiketleme
    valid_flags = regression_to_classification(y_test_np, mean_preds, eta)
    empirical_valid_rate = valid_flags.mean()
    n_test = len(y_test_np)

    print(f"Eta (hata toleransı) = {eta}")
    print(f"Test örnek sayısı = {n_test}")
    print(f"Empirik valid oranı (μ̂) = {empirical_valid_rate:.6f}")

    # Hoeffding Bound (tek örneklem için bilgi)
    n_needed = hoeffding_calculate_n(delta, epsilon, K=1, M=1)
    print(f"Örnek: epsilon={epsilon} ve δ={delta} için gerekli minimum n: {n_needed}")

    # n=1000 vs n=2050: tekrarlı örnekleme ve Hoeffding testleri
    rng = np.random.default_rng(42)
    y_true = y_test_np.reshape(-1)
    y_pred = mean_preds.reshape(-1)

    rates_small = repeat_rates(y_true, y_pred, n_small, eta, n_trials, rng)
    rates_large = repeat_rates(y_true, y_pred, n_large, eta, n_trials, rng)

    mu_hat = float(empirical_valid_rate)
    epsilon_small = hoeffding_calculate_epsilon(n_small, delta)
    epsilon_large = hoeffding_calculate_epsilon(n_large, delta)

    br_small = breach_rate(rates_small, mu_hat, epsilon_small)
    br_large = breach_rate(rates_large, mu_hat, epsilon_large)

    theory_small = 2 * np.exp(-2 * n_small * (epsilon_small ** 2))
    theory_large = 2 * np.exp(-2 * n_large * (epsilon_large ** 2))

    print("\n=== Hoeffding Bound Analizi (Küçük n ile) ===")
    print(f"Güven seviyesi: δ = {delta}")
    print(f"n={n_small}: ε={epsilon_small:.6f}, empirik ihlal oranı={br_small:.3f}, teorik üst sınır={theory_small:.3f}")
    print(f"n={n_large}: ε={epsilon_large:.6f}, empirik ihlal oranı={br_large:.3f}, teorik üst sınır={theory_large:.3f}")

    outside_small = np.sum(np.abs(rates_small - mu_hat) > epsilon_small)
    outside_large = np.sum(np.abs(rates_large - mu_hat) > epsilon_large)

    print(f"\n=== Bound Dışına Çıkan Noktalar ===")
    print(f"n={n_small}: {outside_small}/{n_trials} nokta bound dışında ({outside_small/n_trials*100:.1f}%)")
    print(f"n={n_large}: {outside_large}/{n_trials} nokta bound dışında ({outside_large/n_trials*100:.1f}%)")

    xs = np.arange(1, n_trials+1)
    plot_hoeffding_panel(xs, rates_small, rates_large, mu_hat, epsilon_small, epsilon_large, n_small, n_large, n_trials, eta, delta)

    print(f"\n=== Epsilon Karşılaştırması (Küçük n) ===")
    print(f"n={n_small} için ε = {epsilon_small:.6f}")
    print(f"n={n_large} için ε = {epsilon_large:.6f}")
    print(f"Oran: ε_{n_small}/ε_{n_large} = {epsilon_small/epsilon_large:.3f}")
    print(f"Teorik oran: sqrt({n_large}/{n_small}) = {math.sqrt(n_large/n_small):.3f}")

    print(f"\n=== Bound Dışına Çıkma Analizi ===")
    print(f"n={n_small} için teorik ihlal olasılığı: {theory_small:.6f}")
    print(f"n={n_large} için teorik ihlal olasılığı: {theory_large:.6f}")
    print(f"Beklenen ihlal sayısı n={n_small}: {theory_small * n_trials:.1f}")
    print(f"Beklenen ihlal sayısı n={n_large}: {theory_large * n_trials:.1f}")

if __name__ == "__main__":
    cfg = Config()  
    main(cfg)
