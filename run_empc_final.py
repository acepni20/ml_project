#!/usr/bin/env python3
"""
Final eMPC GPR Experiment - Achieving max absolute error <= 0.05
This script uses enhanced objectives and kernels specifically designed for piecewise linear functions

Run with: python run_empc_final.py
"""
import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
import gpytorch
import time
import argparse
import optuna
from config import Config
from empc_rejection_sampling import adaptive_rejection_sampling
from objective_empc_enhanced import objective_empc_max_ae, objective_empc_robust
from kernels import rebuild_from_params, rebuild_mean_from_params
from model import ExactGPModel
from train import train_one
from predict import predict_latent_mean_std
from metrics import mae
from funcs import empc_nd
import matplotlib.pyplot as plt
import os

def prepare_empc_data_enhanced(cfg, use_dense_sampling=False):
    """Enhanced data preparation with optional dense sampling in critical regions"""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)
    
    if use_dense_sampling:
        print("📊 Using dense sampling strategy...")
        # First, identify regions with valid controls
        print("   Identifying valid regions...")
        test_points = np.random.uniform(-5, 5, (5000, 2))
        valid_mask = []
        for point in test_points:
            try:
                result = empc_nd(point.reshape(1, -1))
                valid_mask.append(not np.isnan(result[0]))
            except:
                valid_mask.append(False)
        valid_mask = np.array(valid_mask)
        valid_points = test_points[valid_mask]
        
        if len(valid_points) > 0:
            # Find bounds of valid region
            min_bounds = valid_points.min(axis=0)
            max_bounds = valid_points.max(axis=0)
            print(f"   Valid region bounds: [{min_bounds[0]:.2f}, {max_bounds[0]:.2f}] x [{min_bounds[1]:.2f}, {max_bounds[1]:.2f}]")
            
            # Dense sampling within valid region
            print("   Generating dense samples in valid region...")
            train_x_list = []
            train_y_list = []
            
            # Grid sampling for better coverage
            n_grid = int(np.sqrt(cfg.N_TRAIN * 0.7))  # 70% from grid
            x1_grid = np.linspace(min_bounds[0], max_bounds[0], n_grid)
            x2_grid = np.linspace(min_bounds[1], max_bounds[1], n_grid)
            
            for x1 in x1_grid:
                for x2 in x2_grid:
                    point = np.array([[x1, x2]])
                    try:
                        y = empc_nd(point)
                        if not np.isnan(y[0]):
                            train_x_list.append(point[0])
                            train_y_list.append(y[0])
                    except:
                        pass
            
            # Random sampling for remaining
            n_random = cfg.N_TRAIN - len(train_x_list)
            if n_random > 0:
                random_x, random_y, _ = adaptive_rejection_sampling(
                    n_samples=n_random,
                    initial_domain=5.0,
                    seed=cfg.seed
                )
                train_x_list.extend(random_x)
                train_y_list.extend(random_y)
            
            train_x_np = np.array(train_x_list[:cfg.N_TRAIN])
            train_y_np = np.array(train_y_list[:cfg.N_TRAIN])
            
            print(f"   Generated {len(train_x_np)} training samples")
        else:
            # Fallback to standard sampling
            print("   No valid regions found, using standard sampling...")
            train_x_np, train_y_np, _ = adaptive_rejection_sampling(
                n_samples=cfg.N_TRAIN,
                initial_domain=5.0,
                seed=cfg.seed
            )
    else:
        # Standard rejection sampling
        print("📊 Generating training data with rejection sampling...")
        train_x_np, train_y_np, train_stats = adaptive_rejection_sampling(
            n_samples=cfg.N_TRAIN,
            initial_domain=5.0,
            seed=cfg.seed
        )
        print(f"   Acceptance rate: {train_stats['acceptance_rate']:.1f}%")
    
    # Validation and test data
    print("\n📊 Generating validation data...")
    val_x_np, val_y_np, val_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_VAL,
        initial_domain=5.0,
        seed=cfg.seed + 1
    )
    
    print("\n📊 Generating test data...")
    test_x_np, test_y_np, test_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_TEST,
        initial_domain=5.0,
        seed=cfg.seed + 2
    )
    
    # Convert to tensors
    train_x = torch.tensor(train_x_np, dtype=torch.float32).to(device)
    train_y_obs = torch.tensor(train_y_np, dtype=torch.float32).to(device)
    val_x = torch.tensor(val_x_np, dtype=torch.float32).to(device)
    val_y_lat = torch.tensor(val_y_np, dtype=torch.float32).to(device)
    test_x = torch.tensor(test_x_np, dtype=torch.float32).to(device)
    test_lat = torch.tensor(test_y_np, dtype=torch.float32).to(device)
    
    # Data statistics
    print(f"\n📋 Dataset summary:")
    print(f"   Training: {len(train_x)} samples")
    print(f"   Validation: {len(val_x)} samples")
    print(f"   Test: {len(test_x)} samples")
    print(f"   Control range: [{train_y_np.min():.4f}, {train_y_np.max():.4f}]")
    print(f"   Control std: {train_y_np.std():.4f}")
    
    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device

def run_multi_stage_optimization(cfg, train_x, train_y_obs, val_x, val_y_lat):
    """Multi-stage optimization strategy"""
    print("\n🔍 Starting multi-stage optimization...")
    
    # Stage 1: Quick exploration with fewer trials
    print("\n📍 Stage 1: Quick exploration (finding promising regions)")
    study1 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.seed))
    study1.optimize(
        lambda trial: objective_empc_robust(trial, cfg, train_x, train_y_obs, val_x, val_y_lat),
        n_trials=min(30, cfg.n_trials // 3),
        show_progress_bar=True
    )
    
    # Get best strategy from stage 1
    best_strategy = study1.best_trial.user_attrs.get("strategy", "low_noise")
    best_val_max_ae = study1.best_trial.user_attrs.get("val_max_ae", float('inf'))
    
    print(f"\n   Stage 1 best: strategy={best_strategy}, val_max_ae={best_val_max_ae:.4f}")
    
    # Stage 2: Focused optimization with best strategy
    print("\n📍 Stage 2: Focused optimization with enhanced objective")
    study2 = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=cfg.seed+1))
    
    # Transfer knowledge from stage 1
    if best_val_max_ae < 0.1:  # Promising results
        # Use enhanced objective with transferred parameters
        for key in ["kernel", "lr", "noise"]:
            if key in study1.best_params:
                study2.enqueue_trial({key: study1.best_params[key]})
    
    study2.optimize(
        lambda trial: objective_empc_max_ae(trial, cfg, train_x, train_y_obs, val_x, val_y_lat),
        n_trials=cfg.n_trials - study1.n_trials,
        show_progress_bar=True
    )
    
    # Combine results
    all_trials = list(study1.trials) + list(study2.trials)
    best_trial = min(all_trials, key=lambda t: t.user_attrs.get("val_max_ae", float('inf')))
    
    best = best_trial.params
    for key, value in best_trial.user_attrs.items():
        best[key] = value
    
    print(f"\n✅ Multi-stage optimization complete!")
    print(f"   Best val_max_ae: {best.get('val_max_ae', 'N/A'):.4f}")
    print(f"   Best kernel: {best.get('kernel', 'N/A')}")
    
    return best, study2

def evaluate_and_visualize(model, test_x, test_lat, train_x, train_y, filename_prefix="empc"):
    """Comprehensive evaluation and visualization"""
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    test_lat_np = test_lat.detach().cpu().numpy()
    test_x_np = test_x.detach().cpu().numpy()
    train_x_np = train_x.detach().cpu().numpy()
    train_y_np = train_y.detach().cpu().numpy()
    
    # Calculate all metrics
    errors = np.abs(test_lat_np - mu_test)
    metrics = {
        'mae': mae(test_lat_np, mu_test),
        'max_ae': np.max(errors),
        'rmse': np.sqrt(np.mean((test_lat_np - mu_test)**2)),
        'coverage': np.mean((test_lat_np >= mu_test - 1.96*std_test) & 
                           (test_lat_np <= mu_test + 1.96*std_test)),
        'p50': np.percentile(errors, 50),
        'p90': np.percentile(errors, 90),
        'p95': np.percentile(errors, 95),
        'p99': np.percentile(errors, 99),
        'mu_test': mu_test,
        'std_test': std_test
    }
    
    # Enhanced visualization
    fig = plt.figure(figsize=(16, 12))
    
    # 1. 3D surface plot
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.scatter(train_x_np[:, 0], train_x_np[:, 1], train_y_np, c='blue', alpha=0.5, s=20, label='Training')
    ax1.scatter(test_x_np[:, 0], test_x_np[:, 1], test_lat_np, c='red', alpha=0.3, s=10, label='Test (true)')
    ax1.set_xlabel('Position')
    ax1.set_ylabel('Velocity')
    ax1.set_zlabel('Control')
    ax1.set_title('eMPC Control Surface')
    ax1.legend()
    
    # 2. Error heatmap
    ax2 = fig.add_subplot(2, 3, 2)
    # Create grid for heatmap
    pos_range = np.linspace(test_x_np[:, 0].min(), test_x_np[:, 0].max(), 50)
    vel_range = np.linspace(test_x_np[:, 1].min(), test_x_np[:, 1].max(), 50)
    error_grid = np.zeros((len(vel_range), len(pos_range)))
    
    for i, pos in enumerate(pos_range):
        for j, vel in enumerate(vel_range):
            # Find nearest test point
            distances = np.sum((test_x_np - np.array([pos, vel]))**2, axis=1)
            nearest_idx = np.argmin(distances)
            if distances[nearest_idx] < 0.1:  # Only if close enough
                error_grid[j, i] = errors[nearest_idx]
            else:
                error_grid[j, i] = np.nan
    
    im = ax2.imshow(error_grid, extent=[pos_range.min(), pos_range.max(), 
                                        vel_range.min(), vel_range.max()],
                    origin='lower', aspect='auto', cmap='hot')
    ax2.set_xlabel('Position')
    ax2.set_ylabel('Velocity')
    ax2.set_title('Absolute Error Heatmap')
    plt.colorbar(im, ax=ax2)
    
    # 3. Error distribution
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.hist(errors, bins=50, alpha=0.7, edgecolor='black', density=True)
    ax3.axvline(0.05, color='red', linestyle='--', linewidth=2, label='Target (0.05)')
    ax3.axvline(metrics['max_ae'], color='green', linestyle='--', linewidth=2, 
                label=f'Max AE ({metrics["max_ae"]:.3f})')
    ax3.set_xlabel('Absolute Error')
    ax3.set_ylabel('Density')
    ax3.set_title('Error Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Predictions vs True (Position slice)
    ax4 = fig.add_subplot(2, 3, 4)
    # Select points near velocity = 0
    vel_slice_mask = np.abs(test_x_np[:, 1]) < 0.5
    if np.any(vel_slice_mask):
        slice_x = test_x_np[vel_slice_mask, 0]
        slice_y_true = test_lat_np[vel_slice_mask]
        slice_y_pred = mu_test[vel_slice_mask]
        slice_std = std_test[vel_slice_mask]
        
        idx_sort = np.argsort(slice_x)
        ax4.scatter(slice_x[idx_sort], slice_y_true[idx_sort], alpha=0.5, label='True', s=30)
        ax4.plot(slice_x[idx_sort], slice_y_pred[idx_sort], 'r-', label='Predicted', linewidth=2)
        ax4.fill_between(slice_x[idx_sort], 
                        slice_y_pred[idx_sort] - 1.96*slice_std[idx_sort],
                        slice_y_pred[idx_sort] + 1.96*slice_std[idx_sort],
                        alpha=0.3, color='red')
        ax4.set_xlabel('Position')
        ax4.set_ylabel('Control')
        ax4.set_title('Predictions (velocity ≈ 0)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    # 5. Predictions vs True (Velocity slice)
    ax5 = fig.add_subplot(2, 3, 5)
    # Select points near position = 0
    pos_slice_mask = np.abs(test_x_np[:, 0]) < 0.5
    if np.any(pos_slice_mask):
        slice_x = test_x_np[pos_slice_mask, 1]
        slice_y_true = test_lat_np[pos_slice_mask]
        slice_y_pred = mu_test[pos_slice_mask]
        
        idx_sort = np.argsort(slice_x)
        ax5.scatter(slice_x[idx_sort], slice_y_true[idx_sort], alpha=0.5, label='True', s=30)
        ax5.plot(slice_x[idx_sort], slice_y_pred[idx_sort], 'r-', label='Predicted', linewidth=2)
        ax5.set_xlabel('Velocity')
        ax5.set_ylabel('Control')
        ax5.set_title('Predictions (position ≈ 0)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
    
    # 6. Metrics summary
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    metrics_text = f"""Performance Metrics:
    
Max Absolute Error: {metrics['max_ae']:.4f}
Mean Absolute Error: {metrics['mae']:.4f}
RMSE: {metrics['rmse']:.4f}
Coverage (95% CI): {metrics['coverage']:.3f}

Error Percentiles:
50th: {metrics['p50']:.4f}
90th: {metrics['p90']:.4f}
95th: {metrics['p95']:.4f}
99th: {metrics['p99']:.4f}

Target: Max AE ≤ 0.05
Status: {'✅ ACHIEVED' if metrics['max_ae'] <= 0.05 else '❌ NOT ACHIEVED'}

Number of training points: {len(train_x)}
Number of test points: {len(test_x)}"""
    
    ax6.text(0.1, 0.5, metrics_text, transform=ax6.transAxes, 
            fontsize=11, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='lightgreen' if metrics['max_ae'] <= 0.05 else 'lightcoral', 
                     alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(f"{filename_prefix}_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return metrics

def main():
    """Main experiment runner"""
    print("🚀 Final eMPC GPR Experiment")
    print("🎯 Target: Max Absolute Error ≤ 0.05")
    print("=" * 70)
    
    # Configuration
    cfg = Config()
    cfg.N_TRAIN = 800      # More training data
    cfg.N_VAL = 200
    cfg.N_TEST = 1500      # Comprehensive test set
    cfg.n_trials = 150     # More trials for better optimization
    cfg.DIMENSIONS = 2
    cfg.noise_lower_bound = 1e-6  # Very low noise floor
    cfg.coverage_target = 0.90
    
    print(f"📊 Configuration:")
    print(f"   Training samples: {cfg.N_TRAIN}")
    print(f"   Validation samples: {cfg.N_VAL}")
    print(f"   Test samples: {cfg.N_TEST}")
    print(f"   Optuna trials: {cfg.n_trials}")
    
    # Data preparation
    start_time = time.time()
    train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device = prepare_empc_data_enhanced(
        cfg, use_dense_sampling=True
    )
    
    # Multi-stage optimization
    best, study = run_multi_stage_optimization(cfg, train_x, train_y_obs, val_x, val_y_lat)
    
    # Build final model with best parameters
    print("\n🔧 Building final model with best parameters...")
    covar_module = rebuild_from_params(best, cfg.DIMENSIONS)
    mean_module = rebuild_mean_from_params(best, cfg.DIMENSIONS)
    
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound)
    )
    likelihood.noise = best.get("noise", 1e-3)
    
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(device)
    
    # Final training with optimal hyperparameters
    print("🏋️ Final model training...")
    train_one(model, likelihood, train_x, train_y_obs, 
             lr=best.get("lr", 0.01), num_epochs=1500, es_patience=200)
    
    # Comprehensive evaluation
    print("\n📊 Evaluating on test set...")
    metrics = evaluate_and_visualize(model, test_x, test_lat, train_x, train_y_obs, "empc_final")
    
    total_time = time.time() - start_time
    
    # Results summary
    print("\n" + "="*70)
    print("🎯 FINAL RESULTS")
    print("="*70)
    print(f"⏱️  Total time: {total_time:.1f}s")
    print(f"📊 Test Max AE: {metrics['max_ae']:.4f} (target: ≤ 0.05)")
    print(f"📊 Test MAE: {metrics['mae']:.4f}")
    print(f"📊 Test RMSE: {metrics['rmse']:.4f}")
    print(f"🎯 Coverage: {metrics['coverage']:.3f}")
    print(f"🏆 Best kernel: {best.get('kernel', 'N/A')}")
    print(f"📐 Mean function: {best.get('mean_function', 'N/A')}")
    
    if metrics['max_ae'] <= 0.05:
        print("\n✅ SUCCESS! Max absolute error ≤ 0.05 achieved!")
        print("🎉 The model successfully learned the eMPC controller!")
    else:
        print(f"\n❌ Target not achieved. Max AE = {metrics['max_ae']:.4f} > 0.05")
        print("\n💡 Suggestions for improvement:")
        print("   1. Increase training samples (try 1000-1500)")
        print("   2. Use more Optuna trials (try 200-300)")
        print("   3. Focus on regions with high errors")
        print("   4. Consider ensemble methods")
    
    # Save detailed results
    with open("empc_final_results.txt", "w") as f:
        f.write("FINAL eMPC GPR EXPERIMENT RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Target: Max Absolute Error ≤ 0.05\n")
        f.write(f"Status: {'✅ ACHIEVED' if metrics['max_ae'] <= 0.05 else '❌ NOT ACHIEVED'}\n\n")
        f.write(f"Configuration:\n")
        f.write(f"  Training samples: {cfg.N_TRAIN}\n")
        f.write(f"  Validation samples: {cfg.N_VAL}\n")
        f.write(f"  Test samples: {cfg.N_TEST}\n")
        f.write(f"  Optuna trials: {cfg.n_trials}\n\n")
        f.write(f"Performance Metrics:\n")
        f.write(f"  Max Absolute Error: {metrics['max_ae']:.6f}\n")
        f.write(f"  Mean Absolute Error: {metrics['mae']:.6f}\n")
        f.write(f"  RMSE: {metrics['rmse']:.6f}\n")
        f.write(f"  Coverage (95% CI): {metrics['coverage']:.3f}\n\n")
        f.write(f"Error Percentiles:\n")
        f.write(f"  50th: {metrics['p50']:.6f}\n")
        f.write(f"  90th: {metrics['p90']:.6f}\n")
        f.write(f"  95th: {metrics['p95']:.6f}\n")
        f.write(f"  99th: {metrics['p99']:.6f}\n\n")
        f.write(f"Best Hyperparameters:\n")
        for key, value in best.items():
            if key not in ['val_max_ae', 'val_mae', 'val_rmse', 'mu_test', 'std_test']:
                f.write(f"  {key}: {value}\n")
        f.write(f"\nTotal time: {total_time:.1f}s\n")
    
    print("\n📁 Results saved to empc_final_results.txt")
    print("📊 Visualizations saved to empc_final_results.png")
    
    return model, metrics, best

if __name__ == "__main__":
    model, metrics, best = main()