# eMPC GPR Model Improvements Summary

## Goal
Achieve test max absolute error ≤ 0.05 for learning the eMPC controller using Gaussian Process Regression.

## Key Improvements Implemented

### 1. **Enhanced Objective Functions** (`objective_mae.py`)
- **`objective_max_ae`**: Focuses primarily on minimizing max absolute error
  - Heavy weight (10x) on max absolute error
  - Secondary weights on MAE and coverage
  - Tracks percentile errors (p90, p95) for better analysis
  - Supports multiple training restarts for robustness

- **`objective_mae_focused`**: Alternative with hard constraint
  - Optimizes MAE with quadratic penalty when max_ae > 0.05
  - Uses very low noise levels suitable for deterministic eMPC

### 2. **Enhanced Kernels for Piecewise Linear Functions** (`kernels_enhanced.py`)
- **Linear+RBF**: Best for piecewise linear with smooth transitions
- **Linear+Matern**: Linear trend with non-smooth corrections
- **Piecewise**: Multiple Matern kernels at different scales
- **SpectralMixture**: Can capture periodic patterns
- **Linear+RQ**: Linear with heavy-tailed components for outliers

### 3. **Improved Objective Function** (`objective_empc_enhanced.py`)
- **`objective_empc_max_ae`**: 
  - Uses enhanced kernel selection
  - Very low noise constraints (1e-6)
  - Multiple training restarts with random initialization
  - Adaptive objective based on whether target is met
  
- **`objective_empc_robust`**:
  - Three strategies: low_noise, adaptive_noise, multi_scale
  - Strategy-specific kernel and training configurations
  - Longer training for low-noise strategy (1500 epochs)

### 4. **Comprehensive Experiment Scripts**

#### `run_empc_experiment.py`
- Basic experiment with configurable objective type
- Supports both max_ae and mae_focused objectives
- Detailed evaluation metrics and visualization
- Saves results and plots

#### `run_empc_final.py` (Main Script)
- **Multi-stage optimization**:
  - Stage 1: Quick exploration to find promising strategies
  - Stage 2: Focused optimization with best approach
  - Knowledge transfer between stages
  
- **Enhanced data preparation**:
  - Optional dense sampling in valid regions
  - Grid sampling for better coverage
  - Automatic detection of valid control regions
  
- **Comprehensive evaluation**:
  - 3D surface plots
  - Error heatmaps
  - Error distribution analysis
  - Position/velocity slice visualizations
  - Detailed metrics summary

### 5. **Key Configuration Changes**
- Increased training samples: 800 (was 300)
- More Optuna trials: 150 (was 50)
- Very low noise floor: 1e-6
- Longer training epochs: 1000-1500
- Multiple restarts for robustness

## How to Run

1. **Install dependencies** (if not already installed):
```bash
pip install torch gpytorch optuna matplotlib numpy scipy
```

2. **Run the final experiment**:
```bash
python3 run_empc_final.py
```

3. **Alternative: Run with specific configurations**:
```bash
# Basic experiment with max_ae objective
python3 run_empc_experiment.py --objective max_ae --n_train 500 --n_trials 100

# With mae_focused objective
python3 run_empc_experiment.py --objective mae_focused --n_train 800 --n_trials 150
```

## Expected Improvements

1. **Better kernel selection**: Linear+RBF/Matern kernels are more suitable for piecewise linear functions
2. **Lower noise levels**: eMPC is deterministic, so very low noise (1e-6) is more appropriate
3. **Multi-stage optimization**: Explores different strategies before focusing on the best
4. **Dense sampling**: Better coverage of the valid control region
5. **Longer training**: More epochs help converge to better solutions
6. **Multiple restarts**: Avoids local minima in the optimization landscape

## Troubleshooting

If max AE > 0.05:
1. Increase training samples to 1000-1500
2. Increase Optuna trials to 200-300
3. Use dense sampling strategy
4. Focus on regions with high errors
5. Consider ensemble methods
6. Try different kernel combinations

## Output Files

- `empc_final_results.png`: Comprehensive visualization
- `empc_final_results.txt`: Detailed metrics and hyperparameters
- Console output shows progress and final results

## Success Criteria

The experiment is successful when:
- Test max absolute error ≤ 0.05
- Good coverage (≥ 0.90)
- Reasonable MAE and RMSE
- Stable predictions across the valid control region