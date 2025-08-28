from datetime import datetime

def save_results_txt(cfg, best_params, evals, filepath="results.txt"):
    lines = []
    lines.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")
    lines.append("=== CONFIG ===")
    for k, v in vars(cfg).items():
        lines.append(f"{k}: {v}")
    lines.append("")
    lines.append("=== BEST PARAMS ===")
    wanted = ["kernel", "mean_function", "lengthscale", "nu", "alpha", "outputscale", "noise", "lr"]
    for k in wanted:
        if k in best_params:
            lines.append(f"{k}: {best_params[k]}")
    lines.append("")
    lines.append("=== LATENT (TRUE FUNCTION) METRICS ===")
    lines.append(f"Train  MAPE: {evals['mape_train_lat']:.6f}")
    lines.append(f"Val    MAPE: {evals['mape_val_lat']:.6f}")
    lines.append(f"Test   MAPE: {evals['mape_test_lat']:.6f}")
    lines.append(
        "Coverage@95% (Train/Val/Test): "
        f"{evals['cov_train']:.3f} / {evals['cov_val']:.3f} / {evals['cov_test']:.3f}"
    )
    lines.append(
        "Mean Variance (Train/Val/Test): "
        f"{evals['mean_var_train']:.6f} / {evals['mean_var_val']:.6f} / {evals['mean_var_test']:.6f}"
    )
    lines.append(f"tau^2 (post-hoc): {evals['tau2']:.6f}")
    lines.append("")
    lines.append("=== TARGETS / CONSTRAINTS ===")
    lines.append(f"coverage_target: {cfg.coverage_target}")
    lines.append(f"var_cap (mean variance cap): {cfg.var_cap}")
    lines.append("")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
