import numpy as np, torch, gpytorch

def predict_latent_mean_std(model, X):
    """Likelihood eklemeden latent posterior (mean, std)."""
    model.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var(False), gpytorch.settings.cholesky_jitter(1e-3):
        pred = model(X)
        mu  = pred.mean.detach().cpu().numpy()
        std = pred.stddev.detach().cpu().numpy()
    std = np.clip(std, 1e-8, None)
    return mu, std
