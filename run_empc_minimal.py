#!/usr/bin/env python3
"""
Minimal eMPC Learning Demo - Pure Python
Demonstrates eMPC sampling and basic learning without external dependencies
Run with: python3 run_empc_minimal.py
"""

import math
import random
import time
from eMPC_di import eMPC_di

def generate_empc_samples_basic(n_samples, domain_range=5.0, max_attempts=None, seed=42):
    """
    Generate eMPC samples using pure Python (no numpy)
    """
    random.seed(seed)
    
    valid_x = []
    valid_y = []
    attempts = 0
    max_attempts = max_attempts or (n_samples * 20)
    
    print(f"🎯 Generating {n_samples} eMPC samples from domain [-{domain_range}, {domain_range}]")
    
    while len(valid_x) < n_samples and attempts < max_attempts:
        # Sample random point from domain
        x1 = random.uniform(-domain_range, domain_range)
        x2 = random.uniform(-domain_range, domain_range)
        candidate_x = [x1, x2]
        
        try:
            # Evaluate eMPC function
            control_output, region = eMPC_di(candidate_x)
            
            # Accept if valid (region > 0 and not NaN)
            if region > 0 and not math.isnan(control_output[0]):
                valid_x.append([x1, x2])
                valid_y.append(control_output[0])
                
                # Progress update
                if len(valid_x) % 50 == 0:
                    acceptance_rate = len(valid_x) / attempts * 100
                    print(f"   Progress: {len(valid_x)}/{n_samples} ({acceptance_rate:.1f}% acceptance)")
            
        except Exception:
            # Invalid point - reject
            pass
        
        attempts += 1
    
    # Calculate statistics
    acceptance_rate = len(valid_x) / attempts * 100 if attempts > 0 else 0
    
    print(f"✅ Generated {len(valid_x)}/{n_samples} samples ({acceptance_rate:.1f}% acceptance)")
    
    return valid_x, valid_y, acceptance_rate

def simple_linear_model(train_x, train_y, test_x):
    """
    Simple linear regression: y = w0 + w1*x1 + w2*x2
    Pure Python implementation
    """
    n = len(train_x)
    
    # Calculate means
    mean_x1 = sum(x[0] for x in train_x) / n
    mean_x2 = sum(x[1] for x in train_x) / n
    mean_y = sum(train_y) / n
    
    # Calculate sums for normal equations
    sum_x1_sq = sum((x[0] - mean_x1)**2 for x in train_x)
    sum_x2_sq = sum((x[1] - mean_x2)**2 for x in train_x)
    sum_x1_x2 = sum((x[0] - mean_x1) * (x[1] - mean_x2) for x in train_x)
    sum_x1_y = sum((x[0] - mean_x1) * (y - mean_y) for x, y in zip(train_x, train_y))
    sum_x2_y = sum((x[1] - mean_x2) * (y - mean_y) for x, y in zip(train_x, train_y))
    
    # Solve 2x2 system for coefficients
    det = sum_x1_sq * sum_x2_sq - sum_x1_x2 * sum_x1_x2
    
    if abs(det) < 1e-12:
        # Fallback to simple mean predictor
        print("   Using mean predictor (singular system)")
        return [mean_y] * len(test_x), [0.1] * len(test_x)
    
    w1 = (sum_x1_y * sum_x2_sq - sum_x2_y * sum_x1_x2) / det
    w2 = (sum_x2_y * sum_x1_sq - sum_x1_y * sum_x1_x2) / det
    w0 = mean_y - w1 * mean_x1 - w2 * mean_x2
    
    # Make predictions
    predictions = []
    for x in test_x:
        pred = w0 + w1 * x[0] + w2 * x[1]
        predictions.append(pred)
    
    # Estimate uncertainty from training residuals
    residuals = []
    for x, y_true in zip(train_x, train_y):
        y_pred = w0 + w1 * x[0] + w2 * x[1]
        residuals.append(abs(y_true - y_pred))
    
    if residuals:
        std_estimate = math.sqrt(sum(r**2 for r in residuals) / len(residuals))
    else:
        std_estimate = 0.1
    
    uncertainties = [std_estimate] * len(test_x)
    
    return predictions, uncertainties

def evaluate_predictions(y_true, y_pred, target_max_ae=0.05):
    """
    Evaluate model predictions - pure Python
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have same length")
    
    # Calculate metrics
    abs_errors = [abs(yt - yp) for yt, yp in zip(y_true, y_pred)]
    
    mae_val = sum(abs_errors) / len(abs_errors)
    max_ae_val = max(abs_errors)
    
    squared_errors = [(yt - yp)**2 for yt, yp in zip(y_true, y_pred)]
    rmse_val = math.sqrt(sum(squared_errors) / len(squared_errors))
    
    goal_met = max_ae_val <= target_max_ae
    
    return {
        'mae': mae_val,
        'max_ae': max_ae_val,
        'rmse': rmse_val,
        'goal_met': goal_met
    }

def adaptive_sampling(n_samples, initial_domain=5.0, seed=42):
    """
    Try different domain sizes to get enough samples
    """
    domains_to_try = [
        (initial_domain, f"Full domain [-{initial_domain}, {initial_domain}]"),
        (4.0, "Reduced domain [-4, 4]"),
        (3.0, "Smaller domain [-3, 3]"),
        (2.5, "Compact domain [-2.5, 2.5]")
    ]
    
    for domain_size, description in domains_to_try:
        print(f"\n🔄 Trying {description}...")
        
        # Quick test with fewer samples
        test_samples = min(25, n_samples // 4)
        test_x, test_y, test_rate = generate_empc_samples_basic(
            test_samples, domain_size, max_attempts=test_samples * 10, seed=seed
        )
        
        if test_rate >= 8.0:  # Reasonable acceptance rate
            print(f"✅ Acceptable rate ({test_rate:.1f}%), using for full sampling")
            
            # Generate full dataset
            final_x, final_y, final_rate = generate_empc_samples_basic(
                n_samples, domain_size, max_attempts=n_samples * 20, seed=seed
            )
            
            return final_x, final_y, final_rate
        else:
            print(f"❌ Low rate ({test_rate:.1f}%), trying smaller domain...")
    
    # Use smallest domain as fallback
    print("⚠️  Using minimal domain [-2.5, 2.5]")
    return generate_empc_samples_basic(n_samples, 2.5, max_attempts=n_samples*30, seed=seed)

def save_minimal_results(results, filename="empc_minimal_results.txt"):
    """Save results to file"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write("MINIMAL eMPC LEARNING EXPERIMENT\n")
        f.write("=" * 45 + "\n\n")
        f.write("🎯 Goal: Maximum Absolute Error <= 0.05\n")
        f.write(f"🏆 Goal achieved: {'✅ YES' if results['metrics']['goal_met'] else '❌ NO'}\n\n")
        
        f.write("Configuration:\n")
        f.write(f"Training samples: {results['n_train']}\n")
        f.write(f"Test samples: {results['n_test']}\n")
        f.write(f"Training acceptance: {results['train_rate']:.1f}%\n")
        f.write(f"Test acceptance: {results['test_rate']:.1f}%\n")
        f.write(f"Control range: [{results['y_range'][0]:.4f}, {results['y_range'][1]:.4f}]\n\n")
        
        f.write("Results:\n")
        f.write(f"Model: Linear regression\n")
        f.write(f"Test MAE: {results['metrics']['mae']:.6f}\n")
        f.write(f"Test Max AE: {results['metrics']['max_ae']:.6f} (target: <= 0.05)\n")
        f.write(f"Test RMSE: {results['metrics']['rmse']:.6f}\n")
        f.write(f"Total time: {results['total_time']:.1f}s\n\n")
        
        if results['metrics']['goal_met']:
            f.write("🎉 SUCCESS! Linear model achieves Max AE goal.\n")
            f.write("For better performance, try GPR with proper hyperparameter tuning.\n")
        else:
            f.write("❌ Linear model doesn't achieve Max AE goal.\n")
            f.write("Recommendations:\n")
            f.write("- Use Gaussian Process Regression (GPR)\n")
            f.write("- Increase training data size\n")
            f.write("- Apply hyperparameter optimization (Optuna)\n")
    
    return filename

def main():
    """
    Main minimal eMPC experiment
    """
    print("🚀 Minimal eMPC Learning Experiment")
    print("🎯 Goal: Maximum Absolute Error <= 0.05")
    print("📦 Using: Pure Python (no external dependencies)")
    print("🤖 Model: Simple linear regression")
    print("=" * 60)
    
    start_time = time.time()
    
    # Configuration
    n_train = 200
    n_test = 100
    seed = 42
    
    print(f"📊 Configuration: Train={n_train}, Test={n_test}, Seed={seed}")
    
    # Generate training data
    print(f"\n📊 Generating training data...")
    train_x, train_y, train_rate = adaptive_sampling(n_train, seed=seed)
    
    if len(train_x) < n_train // 3:
        print(f"⚠️  Warning: Only got {len(train_x)} training samples")
        print("   Consider using a different approach or smaller domain")
    
    # Generate test data  
    print(f"\n📊 Generating test data...")
    test_x, test_y, test_rate = adaptive_sampling(n_test, seed=seed+1000)
    
    if len(test_x) < n_test // 3:
        print(f"⚠️  Warning: Only got {len(test_x)} test samples")
    
    # Data summary
    all_y = train_y + test_y
    y_min, y_max = min(all_y), max(all_y)
    
    print(f"\n📋 Data Summary:")
    print(f"   Training: {len(train_x)} samples ({train_rate:.1f}% acceptance)")
    print(f"   Test: {len(test_x)} samples ({test_rate:.1f}% acceptance)")
    print(f"   Control range: [{y_min:.4f}, {y_max:.4f}]")
    
    # Train model
    print(f"\n🧠 Training linear regression model...")
    y_pred, y_std = simple_linear_model(train_x, train_y, test_x)
    
    # Evaluate
    print(f"\n📊 Evaluating model performance...")
    metrics = evaluate_predictions(test_y, y_pred, target_max_ae=0.05)
    
    total_time = time.time() - start_time
    
    # Results
    print("\n" + "="*60)
    print("🎯 MINIMAL eMPC EXPERIMENT RESULTS")
    print("="*60)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"🤖 Model: Linear regression")
    print(f"📊 Test MAE: {metrics['mae']:.6f}")
    print(f"🎯 Test Max AE: {metrics['max_ae']:.6f} (target: ≤ 0.05)")
    print(f"📈 Test RMSE: {metrics['rmse']:.6f}")
    
    # Goal assessment
    if metrics['goal_met']:
        print(f"✅ SUCCESS: Max AE = {metrics['max_ae']:.6f} ≤ 0.05 🎉")
        print("   Even simple linear regression can work!")
        print("   📈 For better performance, try GPR with hyperparameter tuning")
    else:
        print(f"❌ GOAL NOT MET: Max AE = {metrics['max_ae']:.6f} > 0.05")
        print("   📋 Recommendations:")
        print("   🔸 Use Gaussian Process Regression (GPR)")
        print("   🔸 Increase training data (current: {})".format(len(train_x)))
        print("   🔸 Apply hyperparameter optimization with Optuna")
        print("   🔸 Use composite kernels (RBF+Linear for piecewise functions)")
    
    # Performance classification
    if metrics['mae'] < 0.02:
        print("   🏆 EXCELLENT MAE performance!")
    elif metrics['mae'] < 0.05:
        print("   ✅ GOOD MAE performance")
    else:
        print("   ⚠️  MODERATE MAE performance")
    
    # Save results
    results = {
        'metrics': metrics,
        'n_train': len(train_x),
        'n_test': len(test_x),
        'train_rate': train_rate,
        'test_rate': test_rate,
        'y_range': (y_min, y_max),
        'total_time': total_time
    }
    
    filename = save_minimal_results(results)
    print(f"📁 Results saved to {filename}")
    
    # Next steps guidance
    print(f"\n🚀 Next Steps:")
    print(f"   1. Install required packages: pip install torch gpytorch optuna scikit-learn")
    print(f"   2. Run full experiment: python3 run_empc_experiment.py")
    print(f"   3. For eMPC integration: python3 -m hoeffding_experiment.run_nd_experiment -f empc -d 2")
    
    return metrics['goal_met'], metrics['max_ae']

if __name__ == "__main__":
    main()