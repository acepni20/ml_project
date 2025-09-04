import torch, gpytorch, optuna, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split#
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# Yardımcılar
# -----------------------------
def mape_manual(y_true, y_pred, eps=1e-8):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))#avoid zero

def smape(y_true, y_pred, eps=1e-8):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    return np.mean(np.abs(y_true - y_pred) / (denom + eps))

def sin_1d(x, amp=1.0, freq=1.0, phase=0.0, bias=0.0):
    x = np.asarray(x)
    return amp * np.sin(freq * x + phase) + bias

def rosenbrock_1d(x):
    return (1 - x) ** 2 + 0.1 * (x**2 - x) ** 2

def rosenbrock_2d(xy):
    """
    xy: torch tensor veya numpy array, shape (N, 2)
    """
    x = xy[..., 0]
    y = xy[..., 1]
    return (1 - x) ** 2 + 100 * (y - x ** 2) ** 2

def to2d(t): return t.unsqueeze(-1)#1D veri için, ayırırsın

@dataclass
class Config:
    device_str: str = "cpu"
    N_TRAIN: int = 300
    N_TEST: int = 600
    N_VAL: int = 150
    train_data_noise: float = 0.0#arttıralım
    noise_lower_bound: float = 0.05#this is likelihood noise
    TRAIN_MIN: float = -5.0
    TRAIN_MAX: float = 5.0
    TEST_MIN: float = -5.0
    TEST_MAX: float = 5.0
    seed: int = 42
    n_trials: int = 140
    w_mape: float = 2.0
    w_cov:  float = 50.0
    w_var:  float = 0.15
    coverage_target: float = 0.95
    var_cap: float = 2.0

# -----------------------------
# Veri Hazırlama
# -----------------------------
def prepare_data(cfg: Config):#1d split + val-train split mi kalsın?, prediction vs true values(latent)

    # 2D veri üretimi
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = rosenbrock_2d(all_train_x).float()
    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()
    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x   = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat   = all_train_y_latent[cfg.N_TRAIN:].to(device)
    test_x   = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = rosenbrock_2d(test_x).float()
    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

# -----------------------------
# GP Modeli
# -----------------------------
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, tx, ty, lh, mean_module, covar_module):
        super().__init__(tx, ty, lh)
        self.mean_module = mean_module
        self.covar_module = covar_module
    def forward(self, x):
        m = self.mean_module(x)
        K = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(m, K)

def build_kernel(trial):
    kernel_name = trial.suggest_categorical(
        "kernel", ["RBF", "Matern", "RQ"]#"RBF+Linear", "RQ+Linear", "RBF+RQ" 
    )
    outputscale = trial.suggest_float("outputscale", 0.3, 100.0, log=True)
    if kernel_name == "RBF":
        ls = trial.suggest_float("lengthscale", 1e-3, 10.0, log=True)#10 dan 5 e küçült
        #base = gpytorch.kernels.RBFKernel(); base.lengthscale = ls#
        base = gpytorch.kernels.RBFKernel(ard_num_dims=2)
        base.lengthscale = torch.tensor([ls, ls])
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale
        
    elif kernel_name == "Matern":
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        ls = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        base = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=2)  #ARD?
        base.lengthscale = torch.tensor([ls, ls])
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale
        
    elif kernel_name == "RQ":
        ls = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        base = gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=2)  
        base.lengthscale = torch.tensor([ls, ls])
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale
        

    return kernel_name, covar, outputscale

def build_mean_function(trial):
    mean_type = trial.suggest_categorical("mean_function", ["constant", "linear", "zero"])
    if mean_type == "constant":
        return gpytorch.means.ConstantMean(), mean_type
    elif mean_type == "linear":
        return gpytorch.means.LinearMean(input_size=2), mean_type  
    else:
        return gpytorch.means.ZeroMean(), mean_type

# -----------------------------
# Eğitim yardımcıları
# -----------------------------
def train_one(model, likelihood, train_x, train_y, lr=0.01, max_epochs=450, es_patience=90):#final training + objective training
    model.train(); likelihood.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    best = float("inf"); noimp = 0
    with gpytorch.settings.cholesky_jitter(1e-3):
        for epoch in range(max_epochs):
            opt.zero_grad()
            out = model(train_x)
            loss = -mll(out, train_y)
            loss.backward(); opt.step()
            cur = loss.item()
            if cur < best - 1e-6:
                best, noimp = cur, 0
            else:
                noimp += 1
                if noimp >= es_patience:
                    break
    return best

def predict_latent_mean_std(model, X):#compare with true func. values
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
        pred = model(X)   # LATENT posterior
        mu  = pred.mean.detach().cpu().numpy()
        std = pred.stddev.detach().cpu().numpy()
    std = np.clip(std, 1e-8, None)
    return mu, std

# -----------------------------
# Coverage için post-hoc τ^2 kalibrasyonu 
# -----------------------------
def coverage_with_tau2(mu, std, y_true, tau2):
    s = np.sqrt(std**2 + tau2)
    return np.mean((y_true >= mu - 1.96*s) & (y_true <= mu + 1.96*s))

def calibrate_tau2(mu, std, y_true, target=0.85, max_tau2=4.0, tol=1e-4):#to increase coverage 
    base_cov = coverage_with_tau2(mu, std, y_true, 0.0)
    if base_cov >= target:
        return 0.0
    lo, hi = 0.0, 0.1
    #üst sınırı büyüt, ama makul bir cap ile
    while coverage_with_tau2(mu, std, y_true, hi) < target and hi < max_tau2:
        hi *= 2.0
    hi = min(hi, max_tau2)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cov = coverage_with_tau2(mu, std, y_true, mid)
        if cov >= target:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return hi

# -----------------------------
# Optuna objective: Val MAPE minimize + var + coverage
# -----------------------------
def objective(trial, cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    lr    = trial.suggest_float("lr", 0.003, 0.05, log=True)
    noise = trial.suggest_float("noise", cfg.noise_lower_bound, 1.0, log=True)

    kname, covar_module, outputscale = build_kernel(trial)
    mean_module, mean_type = build_mean_function(trial)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = noise

    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(cfg.device_str)

    # Eğitim (MLL)
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)

    # VAL latent metrikler
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()

    #1. objective: min.MAPE
    val_mape_lat = mape_manual(val_lat, mu_val)
    coverage_val = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
    mean_var_val = np.mean(std_val**2)

    #2. objective: increase coverage
    cov_deficit = max(0.0, cfg.coverage_target - coverage_val)
    #3. objective: protect meaningful varience
    var_excess  = max(0.0, mean_var_val - cfg.var_cap)

    #combined opruna objective
    combined = (
        cfg.w_mape * val_mape_lat +
        cfg.w_cov  * (cov_deficit ** 2) +
        cfg.w_var  * var_excess
    )
    if not np.isfinite(combined):
        return 1e9
    return combined

def run_optuna(cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    print("Optuna: latent Val (MAPE + undercoverage^2 + variance_hinge) minimize ediliyor...")
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda tr: objective(tr, cfg, train_x, train_y_obs, val_x, val_y_lat),
                   n_trials=cfg.n_trials, show_progress_bar=True)
    print("Best params:", study.best_params)
    return study.best_params

def rebuild_from_params(params):
    kname = params["kernel"]
    outputscale = params["outputscale"]
    if kname == "RBF":
        base = gpytorch.kernels.RBFKernel(ard_num_dims=2)
        base.lengthscale = torch.tensor([params["lengthscale"], params["lengthscale"]])
        covar = gpytorch.kernels.ScaleKernel(base)
    elif kname == "Matern":
        base = gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=2)
        base.lengthscale = torch.tensor([params["lengthscale"], params["lengthscale"]])
        covar = gpytorch.kernels.ScaleKernel(base)
    else:  # "RQ"
        base = gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=2)
        base.lengthscale = torch.tensor([params["lengthscale"], params["lengthscale"]])
        covar = gpytorch.kernels.ScaleKernel(base)
    covar.outputscale = outputscale
    return covar

def rebuild_mean_from_params(params):
    if params["mean_function"] == "constant":
        return gpytorch.means.ConstantMean()
    elif params["mean_function"] == "linear":
        return gpytorch.means.LinearMean(input_size=2)
        #return gpytorch.means.LinearMean(input_size=1) #split
    else:
        return gpytorch.means.ZeroMean()



# -----------------------------
# Değerlendirme (SADECE LATENT) — post-hoc τ^2 ile
# -----------------------------
def evaluate_latent_with_additive_calibration(model, train_x, val_x, test_x, coverage_target=0.95, max_tau2=4.0):
    mu_tr, std_tr = predict_latent_mean_std(model, train_x)
    mu_va, std_va = predict_latent_mean_std(model, val_x)
    mu_te, std_te = predict_latent_mean_std(model, test_x)

    lat_tr = rosenbrock_2d(train_x).detach().cpu().numpy()
    lat_va = rosenbrock_2d(val_x).detach().cpu().numpy()
    lat_te = rosenbrock_2d(test_x).detach().cpu().numpy()

    # VAL coverage hedefini sağlayan en küçük τ^2
    tau2 = calibrate_tau2(mu_va, std_va, lat_va, target=coverage_target, max_tau2=max_tau2)

    # Kalibre edilmiş std
    std_tr_c = np.sqrt(std_tr**2 + tau2)
    std_va_c = np.sqrt(std_va**2 + tau2)
    std_te_c = np.sqrt(std_te**2 + tau2)

    # MAPE
    mape_tr = mape_manual(lat_tr, mu_tr)
    mape_va = mape_manual(lat_va, mu_va)
    mape_te = mape_manual(lat_te, mu_te)

    # Coverage (95%) 
    cov_tr = np.mean((lat_tr >= mu_tr - 1.96*std_tr_c) & (lat_tr <= mu_tr + 1.96*std_tr_c))
    cov_va = np.mean((lat_va >= mu_va - 1.96*std_va_c) & (lat_va <= mu_va + 1.96*std_va_c))
    cov_te = np.mean((lat_te >= mu_te - 1.96*std_te_c) & (lat_te <= mu_te + 1.96*std_te_c))

    mean_var_tr = np.mean(std_tr_c**2); mean_var_va = np.mean(std_va_c**2); mean_var_te = np.mean(std_te_c**2)

    return {
        "mape_train_lat": mape_tr, "mape_val_lat": mape_va, "mape_test_lat": mape_te,
        "cov_train": cov_tr, "cov_val": cov_va, "cov_test": cov_te,
        "mean_var_train": mean_var_tr, "mean_var_val": mean_var_va, "mean_var_test": mean_var_te,
        "mu_test": mu_te, "std_test": std_te_c, "tau2": tau2
    }



# -----------------------------
# Tek Grafik: Mean + True Konturlar
# -----------------------------
def plot_mean_with_true_contours(test_x, mu_test, train_x, val_x, title_suffix=""):
    tx = test_x.detach().cpu().numpy()
    x, y = tx[:, 0], tx[:, 1]
    true_test = rosenbrock_2d(test_x).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    cf = ax.tricontourf(x, y, mu_test, levels=30, cmap="viridis")
    ax.tricontour(x, y, true_test, levels=12, colors="k", linewidths=0.7, linestyles="--")
    tr = train_x.detach().cpu().numpy()
    va = val_x.detach().cpu().numpy()
    ax.scatter(tr[:, 0], tr[:, 1], c="crimson", s=16, label="Train", alpha=0.75)
    ax.scatter(va[:, 0], va[:, 1], c="royalblue", s=16, label="Val", alpha=0.75, marker="s")
    ax.set_title(f"GP Tahmin (Mean) + Gerçek Konturlar{title_suffix}")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="upper right")
    fig.colorbar(cf, ax=ax, label="Tahmin (Mean)")
    plt.tight_layout(); plt.show()


# -----------------------------
# Ana workflow
# -----------------------------


from datetime import datetime

def save_results_txt(cfg, best_params, evals, filepath="results.txt"):
    """
    v2 (latent + additive τ² kalibrasyon) çıktılarını düz metin olarak kaydeder.
    """
    lines = []

    # Zaman damgası
    lines.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # --- CONFIG ---
    lines.append("=== CONFIG ===")
    for k, v in vars(cfg).items():
        lines.append(f"{k}: {v}")
    lines.append("")

    # --- BEST PARAMS ---
    lines.append("=== BEST PARAMS ===")
    # İlgili anahtarlar varsa sırayla yaz (kernel'e göre bazıları olmayabilir)
    wanted = ["kernel", "mean_function", "lengthscale", "nu", "alpha",
              "outputscale", "noise", "lr"]
    for k in wanted:
        if k in best_params:
            lines.append(f"{k}: {best_params[k]}")
    lines.append("")

    # --- METRICS (LATENT) ---
    lines.append("=== LATENT (TRUE FUNCTION) METRICS ===")
    lines.append(f"Train  MAPE: {evals['mape_train_lat']:.6f}")
    lines.append(f"Val    MAPE: {evals['mape_val_lat']:.6f}")
    lines.append(f"Test   MAPE: {evals['mape_test_lat']:.6f}")
    lines.append(
        "Coverage@95% (Train/Val/Test): "
        f"{evals['cov_train']:.3f} / {evals['cov_val']:.3f} / {evals['cov_test']:.3f}"
    )
    lines.append(
        "Mean Variance (Train/Val/Test): "
        f"{evals['mean_var_train']:.6f} / {evals['mean_var_val']:.6f} / {evals['mean_var_test']:.6f}"
    )
    lines.append(f"tau^2 (post-hoc): {evals['tau2']:.6f}")
    lines.append("")

    # Hedefler (referans)
    lines.append("=== TARGETS / CONSTRAINTS ===")
    lines.append(f"coverage_target: {cfg.coverage_target}")
    lines.append(f"var_cap (mean variance cap): {cfg.var_cap}")
    lines.append("")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    cfg = Config()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_data(cfg)

    # Optuna
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)

    # En iyi paramlarla final model
    covar_module = rebuild_from_params(best)
    mean_module  = rebuild_mean_from_params(best)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    train_one(model, likelihood, train_x, train_y_obs, lr=best["lr"])

    # Değerlendirme (latent) — VAL coverage hedefini eklemeli kalibrasyonla tamamla
    evals = evaluate_latent_with_additive_calibration(
        model, train_x, val_x, test_x,
        coverage_target=cfg.coverage_target, max_tau2=4.0
    )
    save_results_txt(cfg, best, evals, filepath="results.txt")


    print("\n=== LATENT (TRUE FUNCTION) METRİKLER ===")
    print(f"Train  MAPE: {evals['mape_train_lat']:.6f}")
    print(f"Val    MAPE: {evals['mape_val_lat']:.6f}")
    print(f"Test   MAPE: {evals['mape_test_lat']:.6f}")
    print(f"Coverage@95% (Train/Val/Test): {evals['cov_train']:.3f} / {evals['cov_val']:.3f} / {evals['cov_test']:.3f}")
    print(f"Mean Variance (Train/Val/Test): {evals['mean_var_train']:.6f} / {evals['mean_var_val']:.6f} / {evals['mean_var_test']:.6f}")
    print(f"tau^2 (post-hoc): {evals['tau2']:.4f}")

    # Tek grafik
    plot_mean_with_true_contours(
        test_x, evals["mu_test"], train_x, val_x,
        title_suffix=f"\n(best kernel={best['kernel']}, mean={best['mean_function']}, tau^2={evals['tau2']:.3f})"
    )

if __name__ == "__main__":
    main()


#test verisi train ve val e göre daha makul bir şekilde dağıtılabilir mi
#scale aralıkları kontrol edilebilir



