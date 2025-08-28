import torch, numpy as np
from .config import Config
from .funcs import rosenbrock_2d

def prepare_data(cfg: Config):
    """Train (observed), Val/Test (latent) oluşturur."""
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Train + Val üret
    all_train_x = torch.rand(cfg.N_TRAIN + cfg.N_VAL, 2) * (cfg.TRAIN_MAX - cfg.TRAIN_MIN) + cfg.TRAIN_MIN
    all_train_y_latent = rosenbrock_2d(all_train_x).float()

    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(all_train_y_latent)
        all_train_y_obs = (all_train_y_latent + noise).float()
    else:
        all_train_y_obs = all_train_y_latent.clone()

    train_x = all_train_x[:cfg.N_TRAIN].to(device)
    val_x   = all_train_x[cfg.N_TRAIN:].to(device)

    train_y_obs = all_train_y_obs[:cfg.N_TRAIN].to(device)
    val_y_lat   = all_train_y_latent[cfg.N_TRAIN:].to(device)

    # Test set (latent)
    test_x   = (torch.rand(cfg.N_TEST, 2) * (cfg.TEST_MAX - cfg.TEST_MIN) + cfg.TEST_MIN).to(device)
    test_lat = rosenbrock_2d(test_x).float()

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device
