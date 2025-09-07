import optuna
from .objective import objective
from .config import Config

def run_optuna(cfg: Config, train_x, train_y_obs, val_x, val_y_lat):
    print("Optuna: Simplified MAPE-only objective minimize ediliyor...")
    print("📊 Coverage ve variance hala izlenir ama optimize edilmez")
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(lambda tr: objective(tr, cfg, train_x, train_y_obs, val_x, val_y_lat),
                   n_trials=cfg.n_trials, show_progress_bar=True)
    
    # Show additional metrics from best trial
    best_trial = study.best_trial
    print("Best params:", study.best_params)
    print(f"Best MAPE: {study.best_value:.6f}")
    if hasattr(best_trial, 'user_attrs'):
        if 'coverage' in best_trial.user_attrs:
            print(f"Coverage: {best_trial.user_attrs['coverage']:.3f}")
        if 'variance' in best_trial.user_attrs:
            print(f"Variance: {best_trial.user_attrs['variance']:.6f}")
    
    return study.best_params
