import torch, gpytorch, optuna

def build_kernel_1d(trial: optuna.trial.Trial):
    """1D kernel builder with composite kernels like your original setup."""
    kernel_name = trial.suggest_categorical("kernel", 
        ["RBF", "Matern", "RQ", "RBF+Linear", "RQ+Linear", "RBF+RQ"])
    outputscale = trial.suggest_float("outputscale", 0.3, 100.0, log=True)

    if kernel_name == "RBF":
        lengthscale = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        base = gpytorch.kernels.RBFKernel()
        base.lengthscale = lengthscale
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale

    elif kernel_name == "Matern":
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        lengthscale = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        base = gpytorch.kernels.MaternKernel(nu=nu)
        base.lengthscale = lengthscale
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale

    elif kernel_name == "RQ":
        lengthscale = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        base = gpytorch.kernels.RQKernel(alpha=alpha)
        base.lengthscale = lengthscale
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale

    elif kernel_name == "RBF+Linear":
        lengthscale_rbf = trial.suggest_float("lengthscale_rbf", 0.05, 3.0, log=True)
        rbf = gpytorch.kernels.RBFKernel()
        rbf.lengthscale = lengthscale_rbf
        lin = gpytorch.kernels.LinearKernel()
        covar = gpytorch.kernels.ScaleKernel(rbf + lin)
        covar.outputscale = outputscale

    elif kernel_name == "RQ+Linear":
        lengthscale_rq = trial.suggest_float("lengthscale_rq", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        rq = gpytorch.kernels.RQKernel(alpha=alpha)
        rq.lengthscale = lengthscale_rq
        lin = gpytorch.kernels.LinearKernel()
        covar = gpytorch.kernels.ScaleKernel(rq + lin)
        covar.outputscale = outputscale

    else:  # "RBF+RQ"
        lengthscale_rbf = trial.suggest_float("lengthscale_rbf", 0.05, 3.0, log=True)
        lengthscale_rq = trial.suggest_float("lengthscale_rq", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        rbf = gpytorch.kernels.RBFKernel()
        rbf.lengthscale = lengthscale_rbf
        rq = gpytorch.kernels.RQKernel(alpha=alpha)
        rq.lengthscale = lengthscale_rq
        covar = gpytorch.kernels.ScaleKernel(rbf + rq)
        covar.outputscale = outputscale

    return kernel_name, covar, outputscale

def build_mean_function_1d(trial: optuna.trial.Trial):
    """1D mean function builder."""
    mean_type = trial.suggest_categorical("mean_function", ["constant", "linear", "zero"])
    if mean_type == "constant":
        return gpytorch.means.ConstantMean(), mean_type
    elif mean_type == "linear":
        return gpytorch.means.LinearMean(input_size=1), mean_type
    else:
        return gpytorch.means.ZeroMean(), mean_type

def rebuild_from_params_1d(params: dict):
    """Rebuild 1D kernel from parameters with composite kernel support."""
    kname = params["kernel"]
    outputscale = params["outputscale"]
    
    if kname == "RBF":
        base = gpytorch.kernels.RBFKernel()
        base.lengthscale = params["lengthscale"]
        covar = gpytorch.kernels.ScaleKernel(base)
    elif kname == "Matern":
        base = gpytorch.kernels.MaternKernel(nu=params["nu"])
        base.lengthscale = params["lengthscale"]
        covar = gpytorch.kernels.ScaleKernel(base)
    elif kname == "RQ":
        base = gpytorch.kernels.RQKernel(alpha=params["alpha"])
        base.lengthscale = params["lengthscale"]
        covar = gpytorch.kernels.ScaleKernel(base)
    elif kname == "RBF+Linear":
        rbf = gpytorch.kernels.RBFKernel()
        rbf.lengthscale = params["lengthscale_rbf"]
        lin = gpytorch.kernels.LinearKernel()
        covar = gpytorch.kernels.ScaleKernel(rbf + lin)
    elif kname == "RQ+Linear":
        rq = gpytorch.kernels.RQKernel(alpha=params["alpha"])
        rq.lengthscale = params["lengthscale_rq"]
        lin = gpytorch.kernels.LinearKernel()
        covar = gpytorch.kernels.ScaleKernel(rq + lin)
    else:  # "RBF+RQ"
        rbf = gpytorch.kernels.RBFKernel()
        rbf.lengthscale = params["lengthscale_rbf"]
        rq = gpytorch.kernels.RQKernel(alpha=params["alpha"])
        rq.lengthscale = params["lengthscale_rq"]
        covar = gpytorch.kernels.ScaleKernel(rbf + rq)
    
    covar.outputscale = outputscale
    return covar

def rebuild_mean_from_params_1d(params: dict):
    """Rebuild 1D mean function from parameters."""
    if params["mean_function"] == "constant":
        return gpytorch.means.ConstantMean()
    elif params["mean_function"] == "linear":
        return gpytorch.means.LinearMean(input_size=1)
    else:
        return gpytorch.means.ZeroMean()
