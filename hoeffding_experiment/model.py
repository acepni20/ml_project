import gpytorch

class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, tx, ty, lh, mean_module, covar_module):
        super().__init__(tx, ty, lh)
        self.mean_module = mean_module
        self.covar_module = covar_module
    def forward(self, x):
        m = self.mean_module(x)
        K = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(m, K)
