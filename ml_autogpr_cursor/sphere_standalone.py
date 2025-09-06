"""
Standalone Sphere Function Experiment
VS Code'da direkt ▶️ düğmesi ile çalıştırabilirsiniz!

Bu dosya tüm importları kendi içinde barındırır.
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
import math
from dataclasses import dataclass

# ================================
# CONFIGURATION (config.py yerine)
# ================================
@dataclass
class Config:
    device_str: str = "cpu"
    seed: int = 42
    N_TRAIN: int = 150
    N_VAL: int = 75
    N_TEST: int = 300
    TRAIN_MIN: float = -5.0
    TRAIN_MAX: float = 5.0
    TEST_MIN: float = -5.0
    TEST_MAX: float = 5.0
    train_data_noise: float = 0.0
    noise_lower_bound: float = 0.05
    n_trials: int = 25
    w_mape: float = 2.0
    w_cov: float = 50.0
    w_var: float = 0.15
    coverage_target: float = 0.95
    var_cap: float = 2.0

# ================================
# FUNCTIONS (funcs.py yerine)
# ================================
def sphere_2d(xy):
    """Sphere function: f(x,y) = x^2 + y^2"""
    x = xy[..., 0]
    y = xy[..., 1]
    return x**2 + y**2

# ================================
# METRICS (metrics.py yerine)
# ================================
def mape_manual(y_true, y_pred, eps=1e-8):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))

# ================================
# MODEL (model.py yerine)
# ================================
class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, tx, ty, lh, mean_module, covar_module):
        super().__init__(tx, ty, lh)
        self.mean_module = mean_module
        self.covar_module = covar_module
    def forward(self, x):
        m = self.mean_module(x)
        K = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(m, K)

# ================================
# TRAINING (train.py yerine)
# ================================
def train_one(model, likelihood, train_x, train_y, lr=0.01, max_epochs=450, es_patience=90):
    model.train(); likelihood.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    best = float("inf"); noimp = 0
    with gpytorch.settings.cholesky_jitter(1e-3):
        for _ in range(max_epochs):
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

# ================================
# PREDICTION (predict.py yerine)
# ================================
def predict_latent_mean_std(model, X):
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
        pred = model(X)
        mu = pred.mean.detach().cpu().numpy()
        std = pred.stddev.detach().cpu().numpy()
    std = np.clip(std, 1e-8, None)
    return mu, std

# ================================
# KERNELS (kernels.py yerine)
# ================================
def build_kernel_simple():
    """Simple RQ kernel for standalone version"""
    base = gpytorch.kernels.RQKernel(alpha=0.5, ard_num_dims=2)
    base.lengthscale = torch.tensor([0.5, 0.5])
    covar = gpytorch.kernels.ScaleKernel(base)
    covar.outputscale = 10.0
    return covar

def build_mean_simple():
    """Simple linear mean for standalone version"""
    return gpytorch.means.LinearMean(input_size=2)

# ================================
# MAIN EXPERIMENT
# ================================
def main():
    print("🚀 Standalone Sphere Function GPR Experiment")
    print("=" * 50)
    
    # Configuration
    cfg = Config()
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    
    # Prepare data
    print("\n🔄 Preparing Sphere function data...")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = sphere_2d(all_train_x).float()
    all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    
    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = sphere_2d(test_x).float()

    print("✅ Data prepared!")
    
    # Simple model (no Optuna for simplicity)
    print("\n🎯 Creating and training model...")
    start_time = time.time()
    
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    mean_module = build_mean_simple()
    covar_module = build_kernel_simple()
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    # Train
    train_loss = train_one(model, likelihood, train_x, train_y_obs, lr=0.01)
    
    # Predict and evaluate
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*50)
    print("🎯 SPHERE STANDALONE RESULTS")
    print("="*50)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Model: RQ Kernel + Linear Mean")
    
    # Save results
    with open("sphere_standalone_results.txt", "w") as f:
        f.write("=== STANDALONE SPHERE RESULTS ===\n")
        f.write(f"Runtime: {total_time:.1f}s\n")
        f.write(f"MAPE: {test_mape:.6f}\n")
        f.write(f"Coverage: {coverage:.3f}\n")
    
    print("\n💾 Results saved to sphere_standalone_results.txt")
    print("✅ Experiment completed successfully!")
    
    return test_mape, coverage

if __name__ == "__main__":
    mape, coverage = main()