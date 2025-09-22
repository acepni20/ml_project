#!/usr/bin/env python3
"""
Simple eMPC GPR Learning with Max AE <= 0.05 Goal
Direct implementation without complex dependencies
Run with: python3 run_empc_simple.py
"""

import numpy as np
import time
from eMPC_di import eMPC_di

def generate_empc_samples(n_samples, domain_range=5.0, max_attempts=None, seed=42):
    """
    Generate eMPC samples using rejection sampling
    
    Args:
        n_samples: Number of valid samples needed
        domain_range: Sample from [-domain_range, domain_range]
        max_attempts: Maximum attempts before giving up
        seed: Random seed for reproducibility
    
    Returns:
        valid_x: Array of valid input points [n_samples, 2]
        valid_y: Array of valid outputs [n_samples]
        stats: Dictionary with sampling statistics
    """
    np.random.seed(seed)
    
    valid_x = []
    valid_y = []
    attempts = 0
    max_attempts = max_attempts or (n_samples * 20)
    
    print(f"🎯 Generating {n_samples} eMPC samples from domain [-{domain_range}, {domain_range}]")
    
    while len(valid_x) < n_samples and attempts < max_attempts:
        # Sample random point from domain
        candidate_x = np.random.uniform(-domain_range, domain_range, 2)
        
        try:
            # Evaluate eMPC function
            control_output, region = eMPC_di(candidate_x)
            
            # Accept if valid (region > 0 and not NaN)
            if region > 0 and not np.isnan(control_output[0]):
                valid_x.append(candidate_x.copy())
                valid_y.append(control_output[0])
                
                # Progress update
                if len(valid_x) % 50 == 0:
                    acceptance_rate = len(valid_x) / attempts * 100
                    print(f"   Progress: {len(valid_x)}/{n_samples} valid points ({acceptance_rate:.1f}% acceptance)")
            
        except Exception:
            # Invalid point - reject
            pass
        
        attempts += 1
    
    # Calculate statistics
    final_acceptance_rate = len(valid_x) / attempts * 100 if attempts > 0 else 0
    
    stats = {
        'requested_samples': n_samples,
        'valid_samples': len(valid_x),
        'total_attempts': attempts,
        'acceptance_rate': final_acceptance_rate,
        'domain_range': domain_range
    }
    
    print(f"✅ Sample generation complete:")
    print(f"   Valid samples: {len(valid_x)}/{n_samples}")
    print(f"   Total attempts: {attempts}")
    print(f"   Acceptance rate: {final_acceptance_rate:.1f}%")
    
    return np.array(valid_x), np.array(valid_y), stats

def simple_gpr_sklearn(X_train, y_train, X_test, length_scale=1.0, alpha=1e-10):
    """
    Simple GPR implementation using sklearn for basic testing
    """
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
        
        # Create kernel: Constant * RBF + Noise
        kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale, (1e-2, 1e2)) + WhiteKernel(alpha)
        
        # Create and fit GPR
        gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, random_state=42)
        gpr.fit(X_train, y_train)
        
        # Make predictions
        y_pred, y_std = gpr.predict(X_test, return_std=True)
        
        return y_pred, y_std, gpr
        
    except ImportError:
        print("⚠️  scikit-learn not available, using simple linear model fallback")
        return simple_linear_fallback(X_train, y_train, X_test)

def simple_linear_fallback(X_train, y_train, X_test):
    """
    Simple linear model fallback if scikit-learn is not available
    """
    # Simple linear regression: y = w0 + w1*x1 + w2*x2
    # Add bias term
    X_train_bias = np.column_stack([np.ones(X_train.shape[0]), X_train])
    X_test_bias = np.column_stack([np.ones(X_test.shape[0]), X_test])
    
    # Solve normal equations: w = (X^T X)^-1 X^T y
    try:
        w = np.linalg.solve(X_train_bias.T @ X_train_bias, X_train_bias.T @ y_train)
    except np.linalg.LinAlgError:
        # Use pseudoinverse if singular
        w = np.linalg.pinv(X_train_bias.T @ X_train_bias) @ X_train_bias.T @ y_train
    
    # Predictions
    y_pred = X_test_bias @ w
    
    # Estimate uncertainty (simple residual-based)
    train_pred = X_train_bias @ w
    residuals = y_train - train_pred
    y_std = np.full(len(y_pred), np.std(residuals))
    
    return y_pred, y_std, w

def evaluate_model(y_true, y_pred, target_max_ae=0.05):
    """
    Evaluate model performance with focus on Max AE
    """
    mae_val = np.mean(np.abs(y_true - y_pred))
    max_ae_val = np.max(np.abs(y_true - y_pred))
    rmse_val = np.sqrt(np.mean((y_true - y_pred)**2))
    
    goal_met = max_ae_val <= target_max_ae
    
    return {
        'mae': mae_val,
        'max_ae': max_ae_val, 
        'rmse': rmse_val,
        'goal_met': goal_met
    }

def adaptive_domain_sampling(n_samples, initial_domain=5.0, min_domain=2.0, seed=42):
    """
    Try different domain sizes to get enough samples
    """
    domains_to_try = [
        (initial_domain, f"Full domain [-{initial_domain}, {initial_domain}]"),
        (4.0, "Reduced domain [-4, 4]"), 
        (3.0, "Smaller domain [-3, 3]"),
        (min_domain, f"Minimal domain [-{min_domain}, {min_domain}]")
    ]
    
    for domain_size, description in domains_to_try:
        print(f"\n🔄 Trying {description}...")
        
        # Quick test: sample smaller number to estimate acceptance rate
        test_samples = min(100, n_samples // 4)
        test_x, test_y, test_stats = generate_empc_samples(
            n_samples=test_samples,
            domain_range=domain_size,
            max_attempts=test_samples * 10,
            seed=seed
        )
        
        acceptance_rate = test_stats['acceptance_rate']
        
        if acceptance_rate >= 15.0:  # Reasonable acceptance rate
            print(f"✅ Good acceptance rate ({acceptance_rate:.1f}%), using this domain for full sampling")
            
            # Generate full dataset
            final_x, final_y, final_stats = generate_empc_samples(
                n_samples=n_samples,
                domain_range=domain_size,
                max_attempts=n_samples * 15,
                seed=seed
            )
            
            return final_x, final_y, final_stats
        else:
            print(f"❌ Low acceptance rate ({acceptance_rate:.1f}%), trying smaller domain...")
    
    # If all domains fail, use the smallest one anyway
    print(f"⚠️  All domains have low acceptance rates, using minimal domain [-{min_domain}, {min_domain}]")
    return generate_empc_samples(n_samples, min_domain, max_attempts=n_samples*25, seed=seed)

def save_results(results, filename="empc_simple_results.txt"):
    """Save experiment results to file"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write("SIMPLE eMPC GPR EXPERIMENT RESULTS\n")
        f.write("=" * 50 + "\n\n")
        f.write("Goal: Maximum Absolute Error <= 0.05\n")
        f.write(f"Goal achieved: {'✅ YES' if results['test_metrics']['goal_met'] else '❌ NO'}\n\n")
        
        f.write("Dataset Information:\n")
        f.write(f"Training samples: {results['n_train']}\n")
        f.write(f"Test samples: {results['n_test']}\n")
        f.write(f"Training acceptance rate: {results['train_stats']['acceptance_rate']:.1f}%\n")
        f.write(f"Test acceptance rate: {results['test_stats']['acceptance_rate']:.1f}%\n")
        f.write(f"Control value range: [{results['y_min']:.4f}, {results['y_max']:.4f}]\n\n")
        
        f.write("Model Performance:\n")
        f.write(f"Test MAE: {results['test_metrics']['mae']:.6f}\n")
        f.write(f"Test Max AE: {results['test_metrics']['max_ae']:.6f} (target: <= 0.05)\n")
        f.write(f"Test RMSE: {results['test_metrics']['rmse']:.6f}\n")
        f.write(f"Total time: {results['total_time']:.1f}s\n\n")
    
    return filename

def main():
    """
    Main eMPC GPR experiment
    """
    print("🚀 Simple eMPC GPR Learning Experiment")
    print("🎯 Goal: Maximum Absolute Error <= 0.05")
    print("📊 Using direct eMPC_di.py function")
    print("=" * 60)
    
    start_time = time.time()
    
    # Configuration
    n_train = 300
    n_test = 200
    seed = 42
    
    print(f"📊 Configuration: Train={n_train}, Test={n_test}, Seed={seed}")
    
    # Generate training data
    print(f"\n📊 Generating training data...")
    train_x, train_y, train_stats = adaptive_domain_sampling(n_train, seed=seed)
    
    if len(train_x) < n_train // 2:
        print(f"⚠️  Warning: Only got {len(train_x)} training samples (requested {n_train})")
        print("   Consider reducing domain or increasing max attempts")
    
    # Generate test data with different seed
    print(f"\n📊 Generating test data...")
    test_x, test_y, test_stats = adaptive_domain_sampling(n_test, seed=seed+1000)
    
    if len(test_x) < n_test // 2:
        print(f"⚠️  Warning: Only got {len(test_x)} test samples (requested {n_test})")
    
    # Data summary
    all_y = np.concatenate([train_y, test_y])
    print(f"\n📋 Data Summary:")
    print(f"   Training: {len(train_x)} samples")
    print(f"   Test: {len(test_x)} samples") 
    print(f"   Control range: [{all_y.min():.4f}, {all_y.max():.4f}]")
    print(f"   Control std: {all_y.std():.4f}")
    
    # Train GPR model
    print(f"\n🧠 Training GPR model...")
    try:
        y_pred, y_std, model = simple_gpr_sklearn(train_x, train_y, test_x)
        model_type = "sklearn GPR"
    except:
        print("   Falling back to linear model...")
        y_pred, y_std, model = simple_linear_fallback(train_x, train_y, test_x)
        model_type = "Linear regression"
    
    # Evaluate performance
    print(f"\n📊 Evaluating model performance...")
    test_metrics = evaluate_model(test_y, y_pred, target_max_ae=0.05)
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*60)
    print("🎯 eMPC GPR EXPERIMENT RESULTS")
    print("="*60)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"🤖 Model type: {model_type}")
    print(f"📊 Test MAE: {test_metrics['mae']:.6f}")
    print(f"🎯 Test Max AE: {test_metrics['max_ae']:.6f} (target: ≤ 0.05)")
    print(f"📈 Test RMSE: {test_metrics['rmse']:.6f}")
    
    # Goal assessment
    if test_metrics['goal_met']:
        print(f"✅ SUCCESS: Max AE = {test_metrics['max_ae']:.6f} ≤ 0.05 🎉")
        print("   The GPR model meets the requirement!")
    else:
        print(f"❌ GOAL NOT MET: Max AE = {test_metrics['max_ae']:.6f} > 0.05")
        print("   Suggestions:")
        print("   - Increase training data")
        print("   - Try different kernels/hyperparameters")
        print("   - Check data quality and domain coverage")
    
    # Performance assessment
    if test_metrics['mae'] < 0.02:
        print("   🏆 EXCELLENT MAE performance!")
    elif test_metrics['mae'] < 0.05:
        print("   ✅ GOOD MAE performance")
    else:
        print("   ⚠️  MODERATE MAE performance")
    
    # Save results
    results = {
        'test_metrics': test_metrics,
        'n_train': len(train_x),
        'n_test': len(test_x),
        'train_stats': train_stats,
        'test_stats': test_stats,
        'y_min': all_y.min(),
        'y_max': all_y.max(),
        'total_time': total_time
    }
    
    filename = save_results(results)
    print(f"📁 Results saved to {filename}")
    
    return test_metrics['goal_met'], test_metrics['max_ae']

if __name__ == "__main__":
    main()