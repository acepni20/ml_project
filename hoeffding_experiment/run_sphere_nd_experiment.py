# hoeffding_experiment/run_sphere_nd_experiment.py
import time, warnings
warnings.filterwarnings("ignore")
import torch, numpy as np, gpytorch
from .config import Config
from .funcs import sphere_nd
from .tuning import run_optuna
from .kernels import rebuild_from_params, rebuild_mean_from_params
from .model import ExactGPModel
from .train import train_one
from .predict import predict_latent_mean_std
from .metrics import mape_manual
from .io_utils import save_results_txt

def prepare_sphere_nd(cfg, dim=3):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, dim) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = sphere_nd(all_train_x).float()
    all_train_y_obs = (all_train_y_latent + cfg.train_data_noise * torch.randn_like(all_train_y_latent)).float() if cfg.train_data_noise>0 else all_train_y_latent.clone()
    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x = all_train_x[cfg.N_TRAIN:].to(device)
    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    train_y_lat = all_train_y_latent[:cfg.N_TRAIN].to(device)
    val_y_lat = all_train_y_latent[cfg.N_TRAIN:].to(device)
    test_x = (torch.rand(cfg.N_TEST, dim) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = sphere_nd(test_x).float()
    return train_x, train_y_obs, train_y_lat, val_x, val_y_lat, test_x, test_lat, device

def main():
    cfg = Config(); cfg.N_TRAIN=150; cfg.N_VAL=75; cfg.N_TEST=300; cfg.n_trials=25
    dim = 3
    # tell the tuning/objective and kernel builders the problem dimensionality
    cfg.DIMENSIONS = dim
    train_x, train_y_obs, train_y_lat, val_x, val_y_lat, test_x, test_lat, device = prepare_sphere_nd(cfg, dim=dim)
    best = run_optuna(cfg, train_x, train_y_obs, val_x, val_y_lat)
    covar = rebuild_from_params(best, dimensions=dim)
    mean = rebuild_mean_from_params(best, dimensions=dim)
    lik = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=gpytorch.constraints.GreaterThan(cfg.noise_lower_bound))
    lik.noise = best["noise"]
    model = ExactGPModel(train_x, train_y_obs, lik, mean, covar).to(device)
    train_one(model, lik, train_x, train_y_obs, lr=best["lr"])
    # evaluate (same pattern as sphere runner)
    mu_train, std_train = predict_latent_mean_std(model, train_x)
    mu_val, std_val = predict_latent_mean_std(model, val_x)
    mu_test, std_test = predict_latent_mean_std(model, test_x)
    train_lat_np = train_y_lat.detach().cpu().numpy(); val_lat_np = val_y_lat.detach().cpu().numpy(); test_lat_np = test_lat.detach().cpu().numpy()
    evals = {
      'mape_train_lat': mape_manual(train_lat_np, mu_train),
      'mape_val_lat': mape_manual(val_lat_np, mu_val),
      'mape_test_lat': mape_manual(test_lat_np, mu_test),
      'cov_train': float(np.mean((train_lat_np >= mu_train - 1.96*std_train) & (train_lat_np <= mu_train + 1.96*std_train))),
      'cov_val': float(np.mean((val_lat_np >= mu_val - 1.96*std_val) & (val_lat_np <= mu_val + 1.96*std_val))),
      'cov_test': float(np.mean((test_lat_np >= mu_test - 1.96*std_test) & (test_lat_np <= mu_test + 1.96*std_test))),
      'mean_var_train': float(np.mean(std_train**2)),
      'mean_var_val': float(np.mean(std_val**2)),
      'mean_var_test': float(np.mean(std_test**2)),
    }
    save_results_txt(cfg, best, evals, filepath=f'sphere_{dim}d_results.txt')
    return best, evals

if __name__ == '__main__':
    main()