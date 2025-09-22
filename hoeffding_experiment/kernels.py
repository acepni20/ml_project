import torch, gpytorch, optuna

def build_kernel(trial: optuna.trial.Trial, dimensions: int = 2):
    kernel_name = trial.suggest_categorical("kernel", ["RBF", "Matern", "RQ"])
    outputscale = trial.suggest_float("outputscale", 0.3, 100.0, log=True)

    if kernel_name == "RBF":
        ls = trial.suggest_float("lengthscale", 1e-3, 10.0, log=True)
        base = gpytorch.kernels.RBFKernel(ard_num_dims=dimensions)
        base.lengthscale = torch.tensor([ls]*dimensions)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    elif kernel_name == "Matern":
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        ls = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        base = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=dimensions)
        base.lengthscale = torch.tensor([ls]*dimensions)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    else:  # RQ
        ls = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        base = gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=dimensions)
        base.lengthscale = torch.tensor([ls]*dimensions)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    return kernel_name, covar, outputscale

def build_mean_function(trial: optuna.trial.Trial, dimensions: int = 2):
    mean_type = trial.suggest_categorical("mean_function", ["constant", "linear", "zero"])
    if mean_type == "constant":
        return gpytorch.means.ConstantMean(), mean_type
    elif mean_type == "linear":
        return gpytorch.means.LinearMean(input_size=dimensions), mean_type
    else:
        return gpytorch.means.ZeroMean(), mean_type

def rebuild_from_params(params: dict, dimensions: int = 2):
    kname = params["kernel"]
    outputscale = params["outputscale"]
    if kname == "RBF":
        base = gpytorch.kernels.RBFKernel(ard_num_dims=dimensions)
        base.lengthscale = torch.tensor([params["lengthscale"]] * dimensions)
        covar = gpytorch.kernels.ScaleKernel(base)
    elif kname == "Matern":
        base = gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=dimensions)
        base.lengthscale = torch.tensor([params["lengthscale"]] * dimensions)
        covar = gpytorch.kernels.ScaleKernel(base)
    else:  # RQ
        base = gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=dimensions)
        base.lengthscale = torch.tensor([params["lengthscale"]] * dimensions)
        covar = gpytorch.kernels.ScaleKernel(base)
    covar.outputscale = outputscale
    return covar

def rebuild_mean_from_params(params: dict, dimensions: int = 2):
    if params["mean_function"] == "constant":
        return gpytorch.means.ConstantMean()
    elif params["mean_function"] == "linear":
        return gpytorch.means.LinearMean(input_size=dimensions)
    else:
        return gpytorch.means.ZeroMean()
