from dataclasses import dataclass

@dataclass
class Config:
    # Cihaz & tohum
    device_str: str = "cpu"
    seed: int = 42

    # Veri boyutları
    N_TRAIN: int = 300
    N_VAL:   int = 150
    N_TEST:  int = 600

    # Aralıklar
    TRAIN_MIN: float = -5.0
    TRAIN_MAX: float =  5.0
    TEST_MIN:  float = -5.0
    TEST_MAX:  float =  5.0

    # Eğitim gözlemlerine eklenecek gürültü (std). 0 → deterministik
    train_data_noise: float = 0.0

    # Likelihood gürültüsü için alt sınır (noise floor)
    noise_lower_bound: float = 0.01  # Azaltıldı, daha esnek

    # Optuna arama
    n_trials: int = 200  # ARD dahil daha fazla parametre olduğu için artırıldı

    # Kombine objective ağırlıkları (RMSE eklenmesi ile revize)
    w_mape: float = 1.0   # Azaltıldı, RMSE ile paylaşılacak
    w_cov:  float = 50.0  # Coverage önemli, aynı kaldı
    w_var:  float = 0.1   # Variance cezası hafif azaltıldı

    coverage_target: float = 0.95
    var_cap: float = 3.0  # Variance cap artırıldı, daha esnek
