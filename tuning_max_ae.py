import optuna
from .objective_max_ae import objective_with_max_ae, objective_with_adaptive_max_ae, objective_robust
from .config import Config

def run_optuna_max_ae(cfg: Config, train_x, train_y_obs, val_x, val_y_lat, 
                      objective_type="fixed", max_ae_target=0.05):
    """
    Run Optuna optimization with max AE penalty
    
    Args:
        objective_type: "fixed", "adaptive", or "robust"
        max_ae_target: Maximum allowable absolute error (default 0.05)
    """
    
    if objective_type == "fixed":
        objective_func = lambda tr: objective_with_max_ae(tr, cfg, train_x, train_y_obs, val_x, val_y_lat, max_ae_target)
        print(f"🎯 Optuna: MAE + Coverage + Fixed Max AE Penalty (target ≤ {max_ae_target})")
        
    elif objective_type == "adaptive":
        objective_func = lambda tr: objective_with_adaptive_max_ae(tr, cfg, train_x, train_y_obs, val_x, val_y_lat, max_ae_target)
        print(f"🎯 Optuna: MAE + Coverage + Adaptive Max AE Penalty (target ≤ {max_ae_target})")
        
    elif objective_type == "robust":
        objective_func = lambda tr: objective_robust(tr, cfg, train_x, train_y_obs, val_x, val_y_lat, max_ae_target)
        print(f"🎯 Optuna: MAE + Coverage + 95th Percentile AE Penalty (target ≤ {max_ae_target})")
        
    else:
        raise ValueError("objective_type must be 'fixed', 'adaptive', or 'robust'")
    
    print("🏆 Goals: Minimize MAE + maintain coverage + enforce max AE constraint")
    
    sampler = optuna.samplers.TPESampler(seed=cfg.seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective_func, n_trials=cfg.n_trials, show_progress_bar=True)
    
    print("Best params:", study.best_params)
    print(f"Best combined score: {study.best_value:.6f}")
    
    return study.best_params

def compare_objectives(cfg: Config, train_x, train_y_obs, val_x, val_y_lat, max_ae_target=0.05, n_trials_each=30):
    """
    Compare all three objective functions with reduced trials each
    """
    results = {}
    
    print("🔄 Comparing objective functions...")
    print(f"Running {n_trials_each} trials for each objective type\n")
    
    # Save original n_trials
    original_n_trials = cfg.n_trials
    cfg.n_trials = n_trials_each
    
    try:
        # Test fixed penalty
        print("1️⃣ Testing Fixed Max AE Penalty")
        print("="*50)
        results['fixed'] = run_optuna_max_ae(cfg, train_x, train_y_obs, val_x, val_y_lat, 
                                           "fixed", max_ae_target)
        print()
        
        # Test adaptive penalty  
        print("2️⃣ Testing Adaptive Max AE Penalty")
        print("="*50)
        results['adaptive'] = run_optuna_max_ae(cfg, train_x, train_y_obs, val_x, val_y_lat, 
                                              "adaptive", max_ae_target)
        print()
        
        # Test robust penalty
        print("3️⃣ Testing Robust (95th Percentile) Penalty")
        print("="*50)
        results['robust'] = run_optuna_max_ae(cfg, train_x, train_y_obs, val_x, val_y_lat, 
                                            "robust", max_ae_target)
        print()
        
    finally:
        # Restore original n_trials
        cfg.n_trials = original_n_trials
    
    print("🏁 Comparison Complete!")
    print("="*50)
    for obj_type, params in results.items():
        print(f"{obj_type.capitalize()}: {params}")
    
    return results