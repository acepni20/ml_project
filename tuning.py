import optuna
from .objective import objective
from .config import Config

def run_optuna(cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    print("Optuna: MAPE + Coverage objective (variance removed)")
    print("🎯 Goals: Minimize error + maintain calibration")
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda tr: objective(tr, cfg, train_x, train_y_obs, val_x, val_y_lat),
                   n_trials=cfg.n_trials, show_progress_bar=True)
    
    print("Best params:", study.best_params)
    print(f"Best combined score: {study.best_value:.6f}")
    
    return study.best_params
