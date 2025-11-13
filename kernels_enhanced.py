import torch
import gpytorch
from optuna import Trial

def build_kernel_enhanced(trial: Trial, input_dim=2):
    """Enhanced kernel selection with focus on piecewise linear functions"""
    kernel_name = trial.suggest_categorical("kernel", [
        "Linear+RBF", "Linear+Matern", "Piecewise", "SpectralMixture", 
        "RBF", "Matern", "RQ", "RBF+Matern", "Linear+RQ"
    ])
    outputscale = trial.suggest_float("outputscale", 0.1, 50.0, log=True)

    if kernel_name == "Linear+RBF":
        # Best for piecewise linear with smooth transitions
        ls = trial.suggest_float("rbf_lengthscale", 0.01, 5.0, log=True)
        linear_var = trial.suggest_float("linear_variance", 0.1, 10.0, log=True)
        
        linear = gpytorch.kernels.ScaleKernel(gpytorch.kernels.LinearKernel(ard_num_dims=input_dim))
        linear.outputscale = linear_var
        
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([ls] * input_dim)
        rbf.outputscale = outputscale
        
        covar = linear + rbf
        
    elif kernel_name == "Linear+Matern":
        # Linear trend with non-smooth corrections
        ls = trial.suggest_float("matern_lengthscale", 0.01, 5.0, log=True)
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        linear_var = trial.suggest_float("linear_variance", 0.1, 10.0, log=True)
        
        linear = gpytorch.kernels.ScaleKernel(gpytorch.kernels.LinearKernel(ard_num_dims=input_dim))
        linear.outputscale = linear_var
        
        matern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim))
        matern.base_kernel.lengthscale = torch.tensor([ls] * input_dim)
        matern.outputscale = outputscale
        
        covar = linear + matern
        
    elif kernel_name == "Piecewise":
        # Multiple Matern kernels at different scales for piecewise behavior
        nu = trial.suggest_categorical("nu", [0.5, 1.5])
        ls1 = trial.suggest_float("ls_small", 0.01, 0.5, log=True)
        ls2 = trial.suggest_float("ls_large", 0.5, 5.0, log=True)
        w1 = trial.suggest_float("weight_small", 0.1, 1.0)
        
        matern1 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim))
        matern1.base_kernel.lengthscale = torch.tensor([ls1] * input_dim)
        matern1.outputscale = w1 * outputscale
        
        matern2 = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim))
        matern2.base_kernel.lengthscale = torch.tensor([ls2] * input_dim)
        matern2.outputscale = (1-w1) * outputscale
        
        covar = matern1 + matern2
        
    elif kernel_name == "SpectralMixture":
        # Can capture periodic/quasi-periodic patterns in piecewise functions
        num_mixtures = trial.suggest_int("num_mixtures", 2, 4)
        covar = gpytorch.kernels.SpectralMixtureKernel(
            num_mixtures=num_mixtures, 
            ard_num_dims=input_dim
        )
        # Initialize with reasonable values
        covar.initialize_from_data_empspect(torch.randn(100, input_dim), torch.randn(100))
        covar = gpytorch.kernels.ScaleKernel(covar)
        covar.outputscale = outputscale
        
    elif kernel_name == "Linear+RQ":
        # Linear + heavy-tailed for outliers
        ls = trial.suggest_float("rq_lengthscale", 0.01, 5.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        linear_var = trial.suggest_float("linear_variance", 0.1, 10.0, log=True)
        
        linear = gpytorch.kernels.ScaleKernel(gpytorch.kernels.LinearKernel(ard_num_dims=input_dim))
        linear.outputscale = linear_var
        
        rq = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=input_dim))
        rq.base_kernel.lengthscale = torch.tensor([ls] * input_dim)
        rq.outputscale = outputscale
        
        covar = linear + rq
        
    elif kernel_name == "RBF":
        ls = trial.suggest_float("lengthscale", 0.01, 5.0, log=True)
        base = gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    elif kernel_name == "Matern":
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        ls = trial.suggest_float("lengthscale", 0.01, 5.0, log=True)
        base = gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    elif kernel_name == "RQ":
        ls = trial.suggest_float("lengthscale", 0.01, 5.0, log=True)
        alpha = trial.suggest_float("alpha", 0.1, 2.0, log=True)
        base = gpytorch.kernels.RQKernel(alpha=alpha, ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale
        
    elif kernel_name == "RBF+Matern":
        ls1 = trial.suggest_float("rbf_lengthscale", 0.01, 5.0, log=True)
        ls2 = trial.suggest_float("matern_lengthscale", 0.01, 5.0, log=True)
        nu = trial.suggest_categorical("nu", [0.5, 1.5, 2.5])
        
        rbf = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel(ard_num_dims=input_dim))
        rbf.base_kernel.lengthscale = torch.tensor([ls1] * input_dim)
        
        matern = gpytorch.kernels.ScaleKernel(gpytorch.kernels.MaternKernel(nu=nu, ard_num_dims=input_dim))
        matern.base_kernel.lengthscale = torch.tensor([ls2] * input_dim)
        
        covar = rbf + matern
        
    else:  # Fallback
        ls = trial.suggest_float("lengthscale", 0.01, 5.0, log=True)
        base = gpytorch.kernels.RBFKernel(ard_num_dims=input_dim)
        base.lengthscale = torch.tensor([ls] * input_dim)
        covar = gpytorch.kernels.ScaleKernel(base)
        covar.outputscale = outputscale

    # Composite kernels handle their own scaling
    if kernel_name in ["Linear+RBF", "Linear+Matern", "Piecewise", "Linear+RQ", "RBF+Matern"]:
        return kernel_name, covar, None
    else:
        return kernel_name, covar, outputscale