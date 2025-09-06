"""
Standalone Shifted Sphere Function Experiment
VS Code'da direkt ▶️ düğmesi ile çalıştırabilirsiniz!
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
from dataclasses import dataclass

# ================================
# CONFIGURATION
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
    coverage_target: float = 0.95

# ================================
# FUNCTIONS
# ================================
def shifted_sphere_2d(xy, shift_x=1.5, shift_y=-1.0):
    """Shifted Sphere: f(x,y) = (x-1.5)^2 + (y+1.0)^2"""
    x = xy[..., 0]
    y = xy[..., 1]
    return (x - shift_x)**2 + (y - shift_y)**2

# ================================
# METRICS
# ================================
def mape_manual(y_true, y_pred, eps=1e-8):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps)))

# ================================
# MODEL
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
# TRAINING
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
# PREDICTION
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
# MAIN EXPERIMENT
# ================================
def main():
    print("🚀 Standalone SHIFTED Sphere Function Experiment")
    print("=" * 55)
    
    cfg = Config()
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"🎯 Global minimum: (1.5, -1.0) instead of (0,0)")
    
    # Prepare data
    print("\n🔄 Preparing data...")
    start_time = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = shifted_sphere_2d(all_train_x).float()
    all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    
    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = shifted_sphere_2d(test_x).float()

    # Simple model (fixed parameters for reliability)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    mean_module = gpytorch.means.LinearMean(input_size=2)
    base_kernel = gpytorch.kernels.RQKernel(alpha=0.3, ard_num_dims=2)
    base_kernel.lengthscale = torch.tensor([0.5, 0.5])
    covar_module = gpytorch.kernels.ScaleKernel(base_kernel)
    covar_module.outputscale = 50.0
    
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    print("🎯 Training model...")
    train_loss = train_one(model, likelihood, train_x, train_y_obs, lr=0.02)
    
    # Evaluation
    print("📈 Evaluating...")
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*55)
    print("🎯 SHIFTED SPHERE STANDALONE RESULTS")
    print("="*55)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Model: RQ Kernel + Linear Mean (Fixed Parameters)")
    
    # Save results
    with open("shifted_sphere_standalone_results.txt", "w") as f:
        f.write("=== STANDALONE SHIFTED SPHERE RESULTS ===\n")
        f.write(f"Global minimum: (1.5, -1.0)\n")
        f.write(f"Runtime: {total_time:.1f}s\n")
        f.write(f"MAPE: {test_mape:.6f}\n")
        f.write(f"Coverage: {coverage:.3f}\n")
    
    print("\n💾 Results saved to shifted_sphere_standalone_results.txt")
    print("✅ Shifted Sphere experiment completed!")
    
    # Verification
    test_min = torch.tensor([[1.5, -1.0]])
    min_val = shifted_sphere_2d(test_min).item()
    print(f"\n🔍 Function verification:")
    print(f"   At global minimum (1.5, -1.0): {min_val:.6f} (should be 0)")
    
    return test_mape, coverage

if __name__ == "__main__":
    mape, coverage = main()