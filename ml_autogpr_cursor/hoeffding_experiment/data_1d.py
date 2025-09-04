import torch, numpy as np
from .config import Config
from .funcs import rosenbrock_1d

def prepare_data_1d(cfg: Config):
    """Train (observed), Val/Test (latent) oluşturur - 1D version with linspace sampling."""
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    device = torch.device(cfg.device_str)

    # Use linspace for better coverage (like your original)
    full_train_x_1d = torch.linspace(cfg.TRAIN_MIN, cfg.TRAIN_MAX, cfg.N_TRAIN + cfg.N_VAL)
    full_train_y_latent = torch.tensor([rosenbrock_1d(x.item()) for x in full_train_x_1d], dtype=torch.float32)

    if cfg.train_data_noise > 0:
        noise = cfg.train_data_noise * torch.randn_like(full_train_y_latent)
        full_train_y_obs = (full_train_y_latent + noise).float()
    else:
        full_train_y_obs = full_train_y_latent.clone()

    # Split using sklearn for better distribution (like your original)
    from sklearn.model_selection import train_test_split
    
    X_np = full_train_x_1d.detach().cpu().numpy()
    y_obs_np = full_train_y_obs.detach().cpu().numpy()
    y_lat_np = full_train_y_latent.detach().cpu().numpy()
    
    val_ratio = cfg.N_VAL / (cfg.N_TRAIN + cfg.N_VAL)
    X_tr, X_val, y_obs_tr, y_obs_val, y_lat_tr, y_lat_val = train_test_split(
        X_np, y_obs_np, y_lat_np,
        test_size=val_ratio,
        shuffle=True,
        random_state=cfg.seed
    )
    
    # Convert back to torch and add dimension for GP
    train_x = torch.tensor(X_tr, device=device, dtype=torch.float32).unsqueeze(-1)
    val_x = torch.tensor(X_val, device=device, dtype=torch.float32).unsqueeze(-1)
    train_y_obs = torch.tensor(y_obs_tr, device=device, dtype=torch.float32)
    val_y_lat = torch.tensor(y_lat_val, device=device, dtype=torch.float32)

    # Test set with linspace for smooth plotting
    test_x_1d = torch.linspace(cfg.TEST_MIN, cfg.TEST_MAX, cfg.N_TEST)
    test_x = test_x_1d.unsqueeze(-1).to(device)
    test_lat = torch.tensor([rosenbrock_1d(x.item()) for x in test_x_1d], dtype=torch.float32).to(device)

    return train_x, train_y_obs, val_x, val_y_lat, test_x, test_lat, device
