"""
Investigate why MAPE-only and multi-objective give identical results
This is a fascinating observation that reveals something important!
"""

import torch
import numpy as np
import gpytorch
import time
from hoeffding_experiment.config import Config
from hoeffding_experiment.funcs import sphere_2d
from hoeffding_experiment.kernels import build_kernel, build_mean_function
from hoeffding_experiment.model import ExactGPModel
from hoeffding_experiment.train import train_one
from hoeffding_experiment.predict import predict_latent_mean_std
from hoeffding_experiment.metrics import mape_manual

def test_objective_equivalence():
    """Test if multi-objective reduces to MAPE-only for sphere function"""
    print("🔍 INVESTIGATING IDENTICAL RESULTS PHENOMENON")
    print("=" * 55)
    
    cfg = Config()
    cfg.n_trials = 10  # Quick test
    
    # Generate same data (same seed!)
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")
    
    all_train_x = torch.rand(75, 2) * 10 - 5
    all_train_y_latent = sphere_2d(all_train_x).float()
    
    train_x = all_train_x[:50].to(device)
    val_x = all_train_x[50:].to(device)
    train_y_obs = all_train_y_latent[:50].to(device)
    val_y_lat = all_train_y_latent[50:].to(device)
    
    print("\n🧪 Testing with fixed hyperparameters...")
    
    # Test multiple parameter combinations
    test_configs = [
        {"kernel": "RBF", "ls": 0.5, "out": 10.0, "mean": "constant"},
        {"kernel": "RQ", "ls": 0.4, "out": 70.0, "alpha": 0.2, "mean": "linear"},
        {"kernel": "Matern", "ls": 1.0, "out": 50.0, "nu": 1.5, "mean": "zero"},
    ]
    
    for i, params in enumerate(test_configs):
        print(f"\n📊 Configuration {i+1}: {params['kernel']}")
        
        # Build model
        if params["kernel"] == "RBF":
            base = gpytorch.kernels.RBFKernel(ard_num_dims=2)
            base.lengthscale = torch.tensor([params["ls"], params["ls"]])
            covar = gpytorch.kernels.ScaleKernel(base)
        elif params["kernel"] == "RQ":
            base = gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=2)
            base.lengthscale = torch.tensor([params["ls"], params["ls"]])
            covar = gpytorch.kernels.ScaleKernel(base)
        else:  # Matern
            base = gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=2)
            base.lengthscale = torch.tensor([params["ls"], params["ls"]])
            covar = gpytorch.kernels.ScaleKernel(base)
        
        covar.outputscale = params["out"]
        
        if params["mean"] == "constant":
            mean_module = gpytorch.means.ConstantMean()
        elif params["mean"] == "linear":
            mean_module = gpytorch.means.LinearMean(input_size=2)
        else:
            mean_module = gpytorch.means.ZeroMean()
        
        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        likelihood.noise = 0.1
        
        model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar)
        
        # Train and evaluate
        train_one(model, likelihood, train_x, train_y_obs, lr=0.01)
        mu_val, std_val = predict_latent_mean_std(model, val_x)
        val_lat = val_y_lat.detach().cpu().numpy()
        
        # Calculate all metrics
        mape = mape_manual(val_lat, mu_val)
        coverage = np.mean((val_lat >= mu_val - 1.96*std_val) & (val_lat <= mu_val + 1.96*std_val))
        variance = (std_val**2).mean()
        
        # Calculate different objectives
        mape_only = mape
        
        cov_deficit = max(0.0, 0.95 - coverage)
        var_excess = max(0.0, variance - 2.0)
        multi_objective = 2.0 * mape + 50.0 * (cov_deficit**2) + 0.15 * var_excess
        
        print(f"   MAPE: {mape:.6f}")
        print(f"   Coverage: {coverage:.3f} (deficit: {cov_deficit:.3f})")
        print(f"   Variance: {variance:.6f} (excess: {var_excess:.3f})")
        print(f"   MAPE-only objective: {mape_only:.6f}")
        print(f"   Multi-objective: {multi_objective:.6f}")
        
        # Check if coverage penalty is active
        if cov_deficit > 0:
            print(f"   ⚠️  Coverage penalty active: +{50.0 * cov_deficit**2:.3f}")
        else:
            print(f"   ✅ No coverage penalty (coverage ≥ 95%)")
            
        if var_excess > 0:
            print(f"   ⚠️  Variance penalty active: +{0.15 * var_excess:.3f}")
        else:
            print(f"   ✅ No variance penalty (variance ≤ 2.0)")

def test_seed_determinism():
    """Test if same seed produces identical Optuna paths"""
    print("\n🔍 SEED DETERMINISM TEST")
    print("=" * 30)
    
    # Simulate Optuna sampling with same seed
    import optuna
    
    # Test 1: Same seed
    study1 = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    study2 = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42))
    
    # Sample parameters for first few trials
    for trial_num in range(5):
        trial1 = study1.ask()
        trial2 = study2.ask()
        
        # Sample same parameters
        lr1 = trial1.suggest_float("lr", 0.003, 0.05, log=True)
        lr2 = trial2.suggest_float("lr", 0.003, 0.05, log=True)
        
        kernel1 = trial1.suggest_categorical("kernel", ["RBF", "Matern", "RQ"])
        kernel2 = trial2.suggest_categorical("kernel", ["RBF", "Matern", "RQ"])
        
        print(f"Trial {trial_num}: lr1={lr1:.6f}, lr2={lr2:.6f}, same={lr1==lr2}")
        print(f"Trial {trial_num}: kernel1={kernel1}, kernel2={kernel2}, same={kernel1==kernel2}")
        
        # Tell studies some fake result to continue
        study1.tell(trial1, 0.1)
        study2.tell(trial2, 0.1)

def analyze_sphere_coverage_behavior():
    """Check if sphere function naturally achieves good coverage"""
    print("\n📊 SPHERE FUNCTION COVERAGE ANALYSIS")
    print("=" * 40)
    
    # Generate test data
    torch.manual_seed(42)
    np.random.seed(42)
    
    test_x = torch.rand(100, 2) * 10 - 5
    test_y_true = sphere_2d(test_x).detach().numpy()
    
    # Simulate different GPR uncertainty levels
    uncertainty_levels = [0.1, 0.5, 1.0, 2.0, 5.0]
    
    print("📊 Coverage for different uncertainty levels:")
    for std_level in uncertainty_levels:
        # Simulate GPR with different uncertainty
        mu_pred = test_y_true + np.random.normal(0, 0.01, size=test_y_true.shape)  # Small prediction error
        std_pred = np.full_like(test_y_true, std_level)  # Fixed uncertainty level
        
        coverage = np.mean((test_y_true >= mu_pred - 1.96*std_pred) & (test_y_true <= mu_pred + 1.96*std_pred))
        
        penalty = max(0, 0.95 - coverage)
        penalty_score = 50.0 * penalty**2
        
        print(f"   Std={std_level:.1f}: Coverage={coverage:.3f}, Penalty={penalty_score:.3f}")

if __name__ == "__main__":
    print("🔍 INVESTIGATING WHY RESULTS ARE IDENTICAL")
    print("This could reveal important insights about optimization!")
    print("=" * 60)
    
    # Test 1: Check if objectives are equivalent for sphere
    test_objective_equivalence()
    
    # Test 2: Check if Optuna sampling is deterministic  
    test_seed_determinism()
    
    # Test 3: Check sphere coverage behavior
    analyze_sphere_coverage_behavior()
    
    print("\n🎯 POSSIBLE EXPLANATIONS:")
    print("1. Sphere function naturally achieves good coverage → no penalty")
    print("2. Same random seed → identical Optuna exploration path")
    print("3. Both objectives converge to same global optimum") 
    print("4. Small dataset → limited parameter space exploration")
    
    print("\n💡 NEXT TESTS:")
    print("- Try different random seeds")
    print("- Test on Ackley (harder function)")
    print("- Use more trials (50 instead of 25)")
    print("- Check Optuna trial logs for differences")