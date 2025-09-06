"""
Standalone Ackley Function Experiment  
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
    TRAIN_MIN: float = -3.0  # Smaller domain for Ackley
    TRAIN_MAX: float = 3.0
    TEST_MIN: float = -3.0
    TEST_MAX: float = 3.0
    train_data_noise: float = 0.0
    noise_lower_bound: float = 0.05
    coverage_target: float = 0.95

# ================================
# FUNCTIONS
# ================================
def ackley_2d(xy):
    """Ackley function: Complex multimodal function"""
    x = xy[..., 0]
    y = xy[..., 1]
    a, b, c = 20, 0.2, 2*np.pi
    
    term1 = -a * np.exp(-b * np.sqrt(0.5 * (x**2 + y**2)))
    term2 = -np.exp(0.5 * (np.cos(c*x) + np.cos(c*y)))
    
    return term1 + term2 + a + np.e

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
    print("🚀 Standalone ACKLEY Function Experiment")
    print("⚠️  Multimodal Challenge!")
    print("=" * 55)
    
    cfg = Config()
    print(f"📊 Dataset: Train={cfg.N_TRAIN}, Val={cfg.N_VAL}, Test={cfg.N_TEST}")
    print(f"🎯 Global minimum: (0,0) with local optima everywhere")
    print(f"⚠️  Domain: [-3,3]² (conservative)")
    
    # Function verification
    test_min = torch.tensor([[0.0, 0.0]])
    min_val = ackley_2d(test_min).item()
    test_random = torch.tensor([[1.0, 1.0]])
    random_val = ackley_2d(test_random).item()
    print(f"🔍 Function verification:")
    print(f"   At (0,0): {min_val:.6f} (should be ~0)")
    print(f"   At (1,1): {random_val:.6f} (should be ~3.6)")
    
    # Prepare data
    print("\n🔄 Preparing Ackley data...")
    start_time = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = ackley_2d(all_train_x).float()
    all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    
    test_x = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = ackley_2d(test_x).float()

    # Model (optimized for Ackley based on cloud results)
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    mean_module = gpytorch.means.ZeroMean()  # Zero mean works best for Ackley
    base_kernel = gpytorch.kernels.RQKernel(alpha=1.2, ard_num_dims=2)  # High alpha for flexibility
    base_kernel.lengthscale = torch.tensor([0.15, 0.15])  # Small lengthscale for local patterns
    covar_module = gpytorch.kernels.ScaleKernel(base_kernel)
    covar_module.outputscale = 3.0  # Lower scale for Ackley
    
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    print("🎯 Training model (this may take longer due to complexity)...")
    train_loss = train_one(model, likelihood, train_x, train_y_obs, lr=0.04)
    
    # Evaluation
    print("📈 Evaluating performance...")
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_mape = mape_manual(test_lat_np, mu_test)
    coverage = np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*55)
    print("🎯 ACKLEY STANDALONE RESULTS")
    print("="*55)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test MAPE: {test_mape:.6f}")
    print(f"🎯 Coverage: {coverage:.3f}")
    print(f"🏆 Model: RQ Kernel + Zero Mean (Optimized for Multimodal)")
    
    # Save results
    with open("ackley_standalone_results.txt", "w") as f:
        f.write("=== STANDALONE ACKLEY RESULTS ===\n")
        f.write(f"Properties: MULTIMODAL, Non-separable\n")
        f.write(f"Domain: [-3,3]²\n")
        f.write(f"Runtime: {total_time:.1f}s\n")
        f.write(f"MAPE: {test_mape:.6f}\n")
        f.write(f"Coverage: {coverage:.3f}\n")
    
    print("\n💾 Results saved to ackley_standalone_results.txt")
    
    # Performance analysis
    print(f"\n📊 MULTIMODAL PERFORMANCE:")
    print(f"   Expected MAPE for Ackley: 0.05-0.20")
    print(f"   Your MAPE: {test_mape:.6f}")
    if test_mape < 0.1:
        print("   ✅ EXCELLENT - Outstanding for multimodal!")
    elif test_mape < 0.2:
        print("   ✅ VERY GOOD - Great for complex landscape!")
    else:
        print("   ✅ ACCEPTABLE - Challenging function!")
    
    print("✅ Ackley experiment completed!")
    
    return test_mape, coverage

if __name__ == "__main__":
    mape, coverage = main()