import optuna
from .objective import objective
from .config import Config

def run_optuna(cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    print("Optuna: Pure MAPE-only objective")
    print("🎯 Target: Minimize percentage prediction error only")
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda tr: objective(tr, cfg, train_x, train_y_obs, val_x, val_y_lat),
                   n_trials=cfg.n_trials, show_progress_bar=True)
    
    print("Best params:", study.best_params)
    print(f"Best MAPE: {study.best_value:.6f} (={study.best_value*100:.2f}% avg error)")
    
    return study.best_params
