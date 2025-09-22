import torch, gpytorch, optuna

def build_kernel(trial: optuna.trial.Trial, input_dim=2):
    kernel_name = trial.suggest_categorical("kernel", ["RBF", "Matern", "RQ", "RBF+Matern", "RBF+RQ", "Matern+RQ", "Linear+RBF"])
    outputscale = trial.suggest_float("outputscale", 0.3, 100.0, log=True)

    if kernel_name == "RBF":
        ls = trial.suggest_float("lengthscale", 1e-3, 10.0, log=True)
        base = gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    elif kernel_name == "Matern":
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        ls = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        base = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    elif kernel_name == "RQ":
        ls = trial.suggest_float("lengthscale", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        base = gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    # COMPOSITE KERNELS for complex piecewise-linear functions like eMPC
    elif kernel_name == "RBF+Matern":
        # Additive: smooth global + local structure
        ls1 = trial.suggest_float("rbf_lengthscale", 1e-3, 10.0, log=True)
        ls2 = trial.suggest_float("matern_lengthscale", 0.05, 3.0, log=True)
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([ls1] * input_dim)
        
        matern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim))
        matern.base_kernel.lengthscale = torch.tensor([ls2] * input_dim)
        
        covar = rbf + matern  # Additive kernel
        
    elif kernel_name == "RBF+RQ":
        # Additive: smooth + heavy-tailed for outliers
        ls1 = trial.suggest_float("rbf_lengthscale", 1e-3, 10.0, log=True)
        ls2 = trial.suggest_float("rq_lengthscale", 0.05, 3.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([ls1] * input_dim)
        
        rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=input_dim))
        rq.base_kernel.lengthscale = torch.tensor([ls2] * input_dim)
        
        covar = rbf + rq  # Additive kernel
        
    elif kernel_name == "Matern+RQ":
        # Additive: local structure + heavy-tailed
        ls1 = trial.suggest_float("matern_lengthscale", 0.05, 3.0, log=True)
        ls2 = trial.suggest_float("rq_lengthscale", 0.05, 3.0, log=True)
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        
        matern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim))
        matern.base_kernel.lengthscale = torch.tensor([ls1] * input_dim)
        
        rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=input_dim))
        rq.base_kernel.lengthscale = torch.tensor([ls2] * input_dim)
        
        covar = matern + rq  # Additive kernel
        
    elif kernel_name == "Linear+RBF":
        # Linear trend + smooth deviations (perfect for piecewise-linear!)
        ls = trial.suggest_float("rbf_lengthscale", 1e-3, 10.0, log=True)
        
        linear = gpytorch.kernels.ScaleKernel(gpytorch.kernels.LinearKernel(ard_num_dims=input_dim))
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([ls] * input_dim)
        
        covar = linear + rbf  # Linear baseline + smooth corrections
        
    else:  # Fallback to RBF
        ls = trial.suggest_float("lengthscale", 1e-3, 10.0, log=True)
        base = gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base); covar.outputscale = outputscale

    # Don't override outputscale for composite kernels - they manage their own scaling
    if kernel_name not in ["RBF+Matern", "RBF+RQ", "Matern+RQ", "Linear+RBF"]:
        return kernel_name, covar, outputscale
    else:
        return kernel_name, covar, None  # Composite kernels handle scaling internally

def build_mean_function(trial: optuna.trial.Trial, input_dim=2):
    mean_type = trial.suggest_categorical("mean_function", ["constant", "linear", "zero"])
    if mean_type == "constant":
        return gpytorch.means.ConstantMean(), mean_type
    elif mean_type == "linear":
        return gpytorch.means.LinearMean(input_size=input_dim), mean_type
    else:
        return gpytorch.means.ZeroMean(), mean_type

def rebuild_from_params(params: dict, input_dim=2):
    kname = params["kernel"]
    outputscale = params.get("outputscale", 1.0)
    
    if kname == "RBF":
        base = gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([params["lengthscale"]] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    elif kname == "Matern":
        base = gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([params["lengthscale"]] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    elif kname == "RQ":
        base = gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([params["lengthscale"]] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    # COMPOSITE KERNELS reconstruction
    elif kname == "RBF+Matern":
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([params["rbf_lengthscale"]] * input_dim)
        
        matern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=input_dim))
        matern.base_kernel.lengthscale = torch.tensor([params["matern_lengthscale"]] * input_dim)
        
        covar = rbf + matern
        
    elif kname == "RBF+RQ":
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([params["rbf_lengthscale"]] * input_dim)
        
        rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=input_dim))
        rq.base_kernel.lengthscale = torch.tensor([params["rq_lengthscale"]] * input_dim)
        
        covar = rbf + rq
        
    elif kname == "Matern+RQ":
        matern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=params["nu"], ard_num_dims=input_dim))
        matern.base_kernel.lengthscale = torch.tensor([params["matern_lengthscale"]] * input_dim)
        
        rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel(alpha=params["alpha"], ard_num_dims=input_dim))
        rq.base_kernel.lengthscale = torch.tensor([params["rq_lengthscale"]] * input_dim)
        
        covar = matern + rq
        
    elif kname == "Linear+RBF":
        linear = gpytorch.kernels.ScaleKernel(gpytorch.kernels.LinearKernel(ard_num_dims=input_dim))
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([params["rbf_lengthscale"]] * input_dim)
        
        covar = linear + rbf
        
    else:  # Fallback
        base = gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([params.get("lengthscale", 1.0)] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    return covar

def rebuild_mean_from_params(params: dict, input_dim=2):
    if params["mean_function"] == "constant":
        return gpytorch.means.ConstantMean()
    elif params["mean_function"] == "linear":
        return gpytorch.means.LinearMean(input_size=input_dim)
    else:
        return gpytorch.means.ZeroMean()
