#!/usr/bin/env python3
"""
Test script for max absolute error optimization
Demonstrates the improved objective function with max AE constraint
"""

import torch
import numpy as np
from config import Config
from run_empc_easier import run_empc_experiment_with_optuna
from funcs import get_function_by_name
from metrics import max_absolute_error, mean_absolute_error

def test_max_ae_optimization():
    """
    Test the modified optimization with max AE constraint
    """
    print("🧪 Testing Max Absolute Error Optimization")
    print("=" * 50)
    
    # Configure for max AE testing
    config = Config()
    config.max_ae_target = 0.05  # Your target
    config.w_max_ae = 20.0  # Higher weight for max AE constraint
    config.w_mape = 1.0  # Reduce MAPE weight slightly
    config.w_cov = 30.0  # Reduce coverage weight slightly
    config.n_trials = 30  # Fewer trials for testing
    config.N_TRAIN = 200  # Smaller dataset for testing
    config.N_VAL = 100
    
    print(f"Target Max AE: {config.max_ae_target}")
    print(f"Weights - MAPE: {config.w_mape}, Coverage: {config.w_cov}, Max AE: {config.w_max_ae}")
    
    # Test with different functions
    test_functions = ["sphere", "rosenbrock"]
    
    for func_name in test_functions:
        print(f"\n🎯 Testing with {func_name} function")
        print("-" * 30)
        
        try:
            # Run the experiment
            results = run_empc_experiment_with_optuna(func_name, config)
            
            # Extract key metrics
            analysis = results['analysis']
            gpr_max_ae = analysis['gpr_performance']['max_ae']
            empc_max_ae_mean = analysis['empc_performance']['max_ae_mean']
            
            print(f"✅ GPR Max AE: {gpr_max_ae:.4f} (target: ≤{config.max_ae_target})")
            print(f"✅ eMPC Max AE (mean): {empc_max_ae_mean:.4f}")
            
            # Check if target achieved
            if gpr_max_ae <= config.max_ae_target:
                print(f"🎉 Target achieved for {func_name}!")
            else:
                print(f"⚠️  Target not achieved for {func_name}. Suggestions:")
                suggestion_factor = gpr_max_ae / config.max_ae_target
                print(f"   - Try w_max_ae = {config.w_max_ae * suggestion_factor:.1f}")
                print(f"   - Or increase training data to {int(config.N_TRAIN * suggestion_factor)}")
            
        except Exception as e:
            print(f"❌ Error testing {func_name}: {e}")
            continue
    
    return True

def test_objective_components():
    """
    Test individual components of the objective function
    """
    print("\n🔬 Testing Objective Function Components")
    print("=" * 50)
    
    from objective import objective
    from tuning import run_optuna
    
    config = Config()
    config.max_ae_target = 0.05
    config.w_max_ae = 15.0
    config.n_trials = 5  # Very few for component testing
    
    # Generate simple test data
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Simple 2D data
    train_x = torch.randn(50, 2)
    train_y_obs = torch.sum(train_x**2, dim=1) + torch.randn(50) * 0.1
    val_x = torch.randn(25, 2)
    val_y_lat = torch.sum(val_x**2, dim=1)
    
    print("Generated test data:")
    print(f"  Train: {train_x.shape}, Val: {val_x.shape}")
    print(f"  Target Max AE: {config.max_ae_target}")
    
    # Test a few trials manually to see objective components
    import optuna
    
    def test_objective(trial):
        """Test wrapper to print objective components"""
        result = objective(trial, config, train_x, train_y_obs, val_x, val_y_lat)
        
        # Get trial number for logging
        trial_num = trial.number
        print(f"    Trial {trial_num}: objective = {result:.6f}")
        
        return result
    
    # Run a few test trials
    study = optuna.create_study(direction="minimize")
    study.optimize(test_objective, n_trials=3, show_progress_bar=False)
    
    print(f"Best objective value: {study.best_value:.6f}")
    print(f"Best params: {study.best_params}")
    
    return True

def suggest_optimization_strategies():
    """
    Provide suggestions for achieving max AE target
    """
    print("\n💡 Optimization Strategies for Max AE ≤ 0.05")
    print("=" * 50)
    
    strategies = [
        {
            "name": "Increase Max AE Weight",
            "description": "Higher penalty for violating max AE constraint",
            "config_change": "w_max_ae = 25.0 to 50.0",
            "pros": "Direct constraint enforcement",
            "cons": "May sacrifice other metrics"
        },
        {
            "name": "More Training Data",
            "description": "Better model coverage reduces max errors",
            "config_change": "N_TRAIN = 500 to 1000",
            "pros": "Improves all metrics",
            "cons": "Higher computational cost"
        },
        {
            "name": "Adaptive Sampling",
            "description": "Focus training data in high-error regions",
            "config_change": "Use empc_rejection_sampling.py",
            "pros": "Targeted improvement",
            "cons": "More complex implementation"
        },
        {
            "name": "Kernel Optimization",
            "description": "Better kernel choice for smoother predictions",
            "config_change": "Try Matern kernels with lower ν",
            "pros": "Better uncertainty quantification",
            "cons": "Problem-dependent"
        },
        {
            "name": "Multi-objective Approach",
            "description": "Pareto optimization for competing objectives",
            "config_change": "Use NSGA-II or similar",
            "pros": "Balanced solution",
            "cons": "More complex optimization"
        }
    ]
    
    for i, strategy in enumerate(strategies, 1):
        print(f"\n{i}. {strategy['name']}")
        print(f"   Description: {strategy['description']}")
        print(f"   Config: {strategy['config_change']}")
        print(f"   Pros: {strategy['pros']}")
        print(f"   Cons: {strategy['cons']}")
    
    print("\n🎯 Recommended Configuration for Max AE ≤ 0.05:")
    print("-" * 40)
    recommended_config = """
config = Config()
config.max_ae_target = 0.05
config.w_max_ae = 30.0      # High penalty for max AE violations
config.w_mape = 1.0         # Reduce MAPE weight
config.w_cov = 20.0         # Reduce coverage weight slightly
config.N_TRAIN = 400        # More training data
config.n_trials = 100       # More optimization trials
config.noise_lower_bound = 0.01  # Lower noise floor
"""
    print(recommended_config)
    
    return True

if __name__ == "__main__":
    print("🚀 Max Absolute Error Optimization Test Suite")
    print("=" * 60)
    
    # Run tests
    test_objective_components()
    suggest_optimization_strategies()
    
    # Ask before running full test (it takes time)
    print("\n" + "="*60)
    print("⏰ Full optimization test will take several minutes...")
    print("📝 Check the suggested configurations above first!")
    
    # For automatic execution, uncomment the line below:
    # test_max_ae_optimization()
    
    print("\n✅ Test suite completed. Use the recommendations above to achieve max AE ≤ 0.05")