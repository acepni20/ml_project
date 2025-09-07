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
    noise_lower_bound: float = 0.05

    # Optuna arama
    n_trials: int = 50#make 50 for faster demo, 140

    # Simplified objective: MAPE-only optimization
    # (Coverage and variance still monitored but not optimized)
    
    # Monitoring targets (for reporting only)
    coverage_target: float = 0.95  # Still track if coverage is good
    var_cap: float = 2.0           # Still monitor variance levels
