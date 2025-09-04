import optuna
from .objective_1d import objective_1d
from .config import Config

def run_optuna_1d(cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    """1D Optuna optimization."""
    print("🔍 Optimizing 1D GPR hyperparameters with Optuna...")
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    
    # Add error handling for failed trials
    def safe_objective(trial):
        try:
            return objective_1d(trial, cfg, train_x, train_y_obs, val_x, val_y_lat)
        except Exception as e:
            print(f"⚠️  Trial {trial.number} failed: {str(e)[:50]}...")
            return 1e6
    
    study.optimize(safe_objective, n_trials=cfg.n_trials, show_progress_bar=True, 
                   catch=(Exception,))  # Catch exceptions gracefully
    print(f"✅ Best 1D params: {study.best_params}")
    return study.best_params
