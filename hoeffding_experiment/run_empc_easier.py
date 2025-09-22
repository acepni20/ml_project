"""
Run eMPC experiments with GPR hyperparameter optimization
Integrates eMPC control with Optuna-optimized GPR models
"""

import torch
import numpy as np
import gpytorch
from .config import Config
from .tuning import run_optuna
from .model import ExactGPModel
from .kernels import build_kernel, build_mean_function
from .train import train_one
from .eMPC_easier import run_empc_simulation, evaluate_empc_performance
from .empc_rejection_sampling import generate_empc_training_data, eMPCRejectionSampler
from .metrics import max_absolute_error, mean_absolute_error, mape_manual
import matplotlib.pyplot as plt

def run_empc_experiment_with_optuna(function_name: str = "sphere", config: Config = None):
    """
    Run complete eMPC experiment with Optuna hyperparameter optimization
    """
    if config is None:
        config = Config()
    
    print(f"🎯 Running eMPC experiment with {function_name} function")
    print(f"Target max AE: {config.max_ae_target}")
    print(f"Dimensions: {config.DIMENSIONS}")
    
    # Generate eMPC-focused training data
    bounds = [(config.TRAIN_MIN, config.TRAIN_MAX) for _ in range(config.DIMENSIONS)]
    
    print("📊 Generating eMPC-focused training data...")
    train_x, train_y_lat, val_x, val_y_lat = generate_empc_training_data(
        function_name, config.N_TRAIN, config.N_VAL, bounds, config.DIMENSIONS
    )
    
    # Add observation noise to training data
    train_y_obs = train_y_lat + torch.randn_like(train_y_lat) * config.train_data_noise
    
    print("🔧 Running Optuna hyperparameter optimization...")
    best_params = run_optuna(config, train_x, train_y_obs, val_x, val_y_lat)
    
    print("🏗️  Building optimized model...")
    # Build final model with best parameters
    final_model = build_final_model(best_params, config, train_x, train_y_obs)
    
    print("🎮 Running eMPC simulations...")
    # Evaluate eMPC performance
    empc_results = evaluate_empc_with_model(final_model, config)
    
    print("📈 Analyzing results...")
    # Analyze and report results
    analysis_results = analyze_empc_results(final_model, val_x, val_y_lat, empc_results, config)
    
    return {
        'best_params': best_params,
        'model': final_model,
        'empc_results': empc_results,
        'analysis': analysis_results
    }

def build_final_model(best_params: dict, config: Config, train_x: torch.Tensor, train_y_obs: torch.Tensor):
    """Build the final model with optimized hyperparameters"""
    
    # Extract parameters
    lr = best_params['lr']
    noise = best_params['noise']
    
    # Build kernel and mean function based on best params
    # This is a simplified version - you may need to adapt based on your kernel selection
    if 'kernel_type' in best_params:
        kernel_type = best_params['kernel_type']
    else:
        kernel_type = 'RBF'  # Default
    
    if kernel_type == 'RBF':
        covar_module = gpytorch.kernels.RBFKernel(
            lengthscale=best_params.get('lengthscale', 1.0)
        )
    elif kernel_type == 'Matern':
        covar_module = gpytorch.kernels.MaternKernel(
            nu=best_params.get('nu', 2.5),
            lengthscale=best_params.get('lengthscale', 1.0)
        )
    else:
        covar_module = gpytorch.kernels.RBFKernel()
    
    # Scale kernel
    covar_module = gpytorch.kernels.ScaleKernel(covar_module)
    covar_module.outputscale = best_params.get('outputscale', 1.0)
    
    # Mean function
    if best_params.get('mean_type', 'zero') == 'constant':
        mean_module = gpytorch.means.ConstantMean()
        if 'mean_constant' in best_params:
            mean_module.constant = best_params['mean_constant']
    else:
        mean_module = gpytorch.means.ZeroMean()
    
    # Likelihood
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=gpytorch.constraints.GreaterThan(config.noise_lower_bound)
    )
    likelihood.noise = noise
    
    # Model
    model = ExactGPModel(train_x, train_y_obs, likelihood, mean_module, covar_module).to(config.device_str)
    
    # Train the final model
    train_one(model, likelihood, train_x, train_y_obs, lr=lr)
    
    return model

def evaluate_empc_with_model(model, config: Config, n_simulations: int = 20):
    """Evaluate eMPC performance using the trained GPR model"""
    
    print(f"Running {n_simulations} eMPC simulations...")
    
    # Evaluate basic eMPC performance
    basic_performance = evaluate_empc_performance(model, n_simulations)
    
    # Run detailed simulations for analysis
    detailed_results = []
    
    for i in range(n_simulations):
        initial_state = np.random.uniform(-2.0, 2.0)
        states, controls = run_empc_simulation(
            model, 
            initial_state=initial_state,
            simulation_steps=50,
            reference=0.0
        )
        
        # Calculate metrics
        reference = np.zeros_like(states)
        max_ae = max_absolute_error(reference, states)
        mean_ae = mean_absolute_error(reference, states)
        final_error = abs(states[-1] - 0.0)  # Final tracking error
        
        detailed_results.append({
            'simulation_id': i,
            'initial_state': initial_state,
            'max_ae': max_ae,
            'mean_ae': mean_ae,
            'final_error': final_error,
            'states': states,
            'controls': controls
        })
    
    return {
        'basic_performance': basic_performance,
        'detailed_results': detailed_results,
        'config': config
    }

def analyze_empc_results(model, val_x: torch.Tensor, val_y_lat: torch.Tensor, 
                        empc_results: dict, config: Config):
    """Analyze eMPC results and compare with targets"""
    
    from .predict import predict_latent_mean_std
    
    # GPR validation performance
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    val_lat = val_y_lat.detach().cpu().numpy()
    
    gpr_max_ae = max_absolute_error(val_lat, mu_val)
    gpr_mean_ae = mean_absolute_error(val_lat, mu_val)
    gpr_mape = mape_manual(val_lat, mu_val)
    
    # eMPC performance
    empc_basic = empc_results['basic_performance']
    detailed = empc_results['detailed_results']
    
    empc_max_ae_values = [r['max_ae'] for r in detailed]
    empc_mean_ae_values = [r['mean_ae'] for r in detailed]
    final_errors = [r['final_error'] for r in detailed]
    
    # Analysis
    analysis = {
        'gpr_performance': {
            'max_ae': gpr_max_ae,
            'mean_ae': gpr_mean_ae,
            'mape': gpr_mape,
            'target_achieved': gpr_max_ae <= config.max_ae_target
        },
        'empc_performance': {
            'max_ae_mean': np.mean(empc_max_ae_values),
            'max_ae_std': np.std(empc_max_ae_values),
            'max_ae_max': np.max(empc_max_ae_values),
            'mean_ae_mean': np.mean(empc_mean_ae_values),
            'final_error_mean': np.mean(final_errors),
            'final_error_std': np.std(final_errors),
            'success_rate': np.mean([r['final_error'] < 0.1 for r in detailed])  # Within 0.1 of target
        },
        'target_analysis': {
            'max_ae_target': config.max_ae_target,
            'gpr_meets_target': gpr_max_ae <= config.max_ae_target,
            'empc_meets_target': np.mean(empc_max_ae_values) <= config.max_ae_target,
            'empc_worst_case': np.max(empc_max_ae_values)
        }
    }
    
    # Print results
    print("\n" + "="*60)
    print("📊 EXPERIMENT RESULTS")
    print("="*60)
    
    print(f"\n🎯 GPR Model Performance:")
    print(f"   Max Absolute Error: {gpr_max_ae:.4f} (target: ≤{config.max_ae_target})")
    print(f"   Mean Absolute Error: {gpr_mean_ae:.4f}")
    print(f"   MAPE: {gpr_mape:.4f}")
    print(f"   Target Achieved: {'✅' if analysis['gpr_performance']['target_achieved'] else '❌'}")
    
    print(f"\n🎮 eMPC Control Performance:")
    print(f"   Max AE (mean±std): {analysis['empc_performance']['max_ae_mean']:.4f}±{analysis['empc_performance']['max_ae_std']:.4f}")
    print(f"   Max AE (worst case): {analysis['empc_performance']['max_ae_max']:.4f}")
    print(f"   Final Error (mean±std): {analysis['empc_performance']['final_error_mean']:.4f}±{analysis['empc_performance']['final_error_std']:.4f}")
    print(f"   Success Rate: {analysis['empc_performance']['success_rate']:.2%}")
    
    print(f"\n🎯 Target Analysis:")
    print(f"   Max AE Target: {config.max_ae_target}")
    print(f"   GPR meets target: {'✅' if analysis['target_analysis']['gpr_meets_target'] else '❌'}")
    print(f"   eMPC meets target: {'✅' if analysis['target_analysis']['empc_meets_target'] else '❌'}")
    
    if not analysis['target_analysis']['gpr_meets_target']:
        print(f"\n💡 Suggestions to achieve max AE ≤ {config.max_ae_target}:")
        print(f"   - Increase w_max_ae weight (current: {config.w_max_ae})")
        print(f"   - Decrease max_ae_target in config")
        print(f"   - Increase training data size")
        print(f"   - Try different kernel types")
    
    return analysis

def plot_empc_results(results: dict, save_path: str = None):
    """Plot eMPC simulation results"""
    
    detailed = results['empc_results']['detailed_results']
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('eMPC Performance Analysis', fontsize=16)
    
    # Plot 1: State trajectories (first 5 simulations)
    ax1 = axes[0, 0]
    for i in range(min(5, len(detailed))):
        states = detailed[i]['states']
        ax1.plot(states, alpha=0.7, label=f'Sim {i+1}')
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.7, label='Reference')
    ax1.set_title('State Trajectories')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('State')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Control inputs (first 5 simulations)
    ax2 = axes[0, 1]
    for i in range(min(5, len(detailed))):
        controls = detailed[i]['controls']
        ax2.plot(controls, alpha=0.7, label=f'Sim {i+1}')
    ax2.set_title('Control Inputs')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Control')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Max absolute error distribution
    ax3 = axes[1, 0]
    max_ae_values = [r['max_ae'] for r in detailed]
    ax3.hist(max_ae_values, bins=15, alpha=0.7, edgecolor='black')
    ax3.axvline(x=results['empc_results']['config'].max_ae_target, color='r', 
                linestyle='--', label=f'Target ({results["empc_results"]["config"].max_ae_target})')
    ax3.set_title('Max Absolute Error Distribution')
    ax3.set_xlabel('Max AE')
    ax3.set_ylabel('Frequency')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Final error vs initial state
    ax4 = axes[1, 1]
    initial_states = [r['initial_state'] for r in detailed]
    final_errors = [r['final_error'] for r in detailed]
    ax4.scatter(initial_states, final_errors, alpha=0.7)
    ax4.set_title('Final Error vs Initial State')
    ax4.set_xlabel('Initial State')
    ax4.set_ylabel('Final Error')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")
    
    return fig

if __name__ == "__main__":
    # Example usage
    config = Config()
    config.max_ae_target = 0.05  # Your target
    config.w_max_ae = 15.0  # Higher weight for max AE constraint
    config.n_trials = 100  # More trials for better optimization
    
    results = run_empc_experiment_with_optuna("sphere", config)
    plot_empc_results(results, "empc_results.png")