import torch, gpytorch, optuna

def build_kernel(trial: optuna.trial.Trial):
    kernel_name = trial.suggest_categorical("kernel", ["RBF", "Matern", "RQ"])
    outputscale = trial.suggest_float("outputscale", 0.3, 100.0, log=True)
    
    # ARD: farklı boyutlar için farklı lengthscale'ler
    use_ard = trial.suggest_categorical("use_ard", [True, False])
    
    if use_ard:
        ls_x = trial.suggest_float("lengthscale_x", 1e-3, 10.0, log=True)
        ls_y = trial.suggest_float("lengthscale_y", 1e-3, 10.0, log=True)
        lengthscales = torch.tensor([ls_x, ls_y])
    else:
        ls = trial.suggest_float("lengthscale", 1e-3, 10.0, log=True)
        lengthscales = torch.tensor([ls, ls])

    if kernel_name == "RBF":
        base = gpytorch.kernels.RBFKernel(ard_num_dims=2)
        base.lengthscale = lengthscales
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    elif kernel_name == "Matern":
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        base = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=2)
        base.lengthscale = lengthscales
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    else:  # RQ
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        base = gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=2)
        base.lengthscale = lengthscales
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    return kernel_name, covar, outputscale

def build_mean_function(trial: optuna.trial.Trial):
    mean_type = trial.suggest_categorical("mean_function", ["constant", "linear", "zero"])
    if mean_type == "constant":
        return gpytorch.means.ConstantMean(), mean_type
    elif mean_type == "linear":
        return gpytorch.means.LinearMean(input_size=2), mean_type
    else:
        return gpytorch.means.ZeroMean(), mean_type

def rebuild_from_params(params: dict):
    kname = params["kernel"]
    outputscale = params["outputscale"]
    
    # ARD desteği
    if params.get("use_ard", False):
        lengthscales = torch.tensor([params["lengthscale_x"], params["lengthscale_y"]])
    else:
        ls = params.get("lengthscale", 1.0)  # fallback
        lengthscales = torch.tensor([ls, ls])
    
    if kname == "RBF":
        base = gpytorch.kernels.RBFKernel(ard_num_dims=2)
        base.lengthscale = lengthscales
        covar = gpytorch.kernels.ScaleKernel(base)
    elif kname == "Matern":
        base = gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=2)
        base.lengthscale = lengthscales
        covar = gpytorch.kernels.ScaleKernel(base)
    else:  # RQ
        base = gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=2)
        base.lengthscale = lengthscales
        covar = gpytorch.kernels.ScaleKernel(base)
    covar.outputscale = outputscale
    return covar

def rebuild_mean_from_params(params: dict):
    if params["mean_function"] == "constant":
        return gpytorch.means.ConstantMean()
    elif params["mean_function"] == "linear":
        return gpytorch.means.LinearMean(input_size=2)
    else:
        return gpytorch.means.ZeroMean()
