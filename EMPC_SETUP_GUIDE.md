# eMPC GPR Learning Setup Guide

## 🎯 Goal
Create a GPR model that learns from eMPC with **Maximum Absolute Error ≤ 0.05**

## 📁 Files Created/Modified

### Core Implementation Files
1. **`run_empc_simple.py`** - Simple eMPC experiment with sklearn fallback
2. **`run_empc_minimal.py`** - Pure Python demo (requires numpy for eMPC_di.py)
3. **`run_empc_experiment.py`** - Full framework integration
4. **`empc_experiment.py`** - Advanced GPyTorch-based experiment
5. **`objective_mae.py`** - Optuna objective optimized for Max AE ≤ 0.05

### Framework Integration
6. **`metrics.py`** - Added `max_ae()` function for maximum absolute error
7. **`funcs.py`** - Added eMPC integration functions (`empc_2d`, `empc_generate_samples`)
8. **`run_nd_experiment.py`** - Added eMPC as benchmark function
9. **`empc_rejection_sampling.py`** - Already contains sophisticated rejection sampling

## 🔧 Setup Instructions

### Method 1: Quick Test (Recommended)
```bash
# Install required packages
pip3 install numpy torch gpytorch optuna scikit-learn matplotlib

# Run simple eMPC experiment
python3 run_empc_simple.py
```

### Method 2: Full Framework
```bash
# Run integrated framework experiment
python3 run_empc_experiment.py

# Or use the nd framework
python3 -m hoeffding_experiment.run_nd_experiment --function empc --dimensions 2
```

### Method 3: Advanced GPyTorch Optimization
```bash
# Run advanced experiment with Optuna hyperparameter optimization
python3 empc_experiment.py
```

## 🧠 What Each Approach Does

### Simple Approach (`run_empc_simple.py`)
- Uses rejection sampling to generate eMPC training data
- Falls back to sklearn GPR or polynomial regression
- **Goal**: Achieve Max AE ≤ 0.05 with basic methods

### Full Framework (`run_empc_experiment.py`)  
- Automatically detects available packages
- Uses GPyTorch if available, otherwise falls back to simpler methods
- Includes proper train/validation/test splits
- **Goal**: Robust eMPC learning with best available tools

### Advanced Optimization (`empc_experiment.py`)
- Full GPyTorch + Optuna hyperparameter optimization  
- Custom objective function focused on Max AE ≤ 0.05
- Composite kernels optimized for piecewise-linear functions
- **Goal**: State-of-the-art eMPC approximation

## 📊 eMPC Function Properties

- **Type**: Piecewise-linear function with 157 regions
- **Input**: 2D (position, velocity) 
- **Output**: Scalar control value
- **Domain**: Effective domain is smaller than [-5,5]² due to validity constraints
- **Challenges**: 
  - Invalid regions return NaN (handled by rejection sampling)
  - Low acceptance rate in some domains (adaptive domain sizing)
  - Piecewise nature requires sophisticated kernels

## 🎯 Success Criteria

1. **Primary Goal**: Maximum Absolute Error ≤ 0.05
2. **Secondary Goals**:
   - Mean Absolute Error < 0.03  
   - Coverage ≥ 95%
   - Reasonable computational time

## 🔍 Key Implementation Features

### Rejection Sampling (`empc_rejection_sampling.py`)
- Adaptive domain sizing (starts at [-5,5], narrows if needed)
- Progress monitoring with acceptance rate tracking
- Robust error handling for invalid eMPC evaluations

### Objective Function (`objective_mae.py`)
- Heavy penalty for Max AE > 0.05 (exponential penalty)
- Balances MAE + Coverage + Max AE constraints
- Tracks additional metrics for analysis

### Kernel Selection
- **RBF + Matern**: Smooth global + local structure
- **Linear + RBF**: Linear trends + smooth corrections (ideal for piecewise)
- **RBF + RQ**: Smooth + heavy-tailed for outliers
- **Matern + RQ**: Local structure + robustness

## 📈 Expected Performance

Based on eMPC properties:
- **Best case**: Max AE = 0.02-0.03 (with optimal hyperparameters)
- **Good case**: Max AE = 0.04-0.05 (with basic GPR)
- **Fallback case**: Max AE = 0.06-0.08 (with simple models)

## 🚀 Quick Start Commands

```bash
# Test if everything works (when packages available)
python3 run_empc_simple.py

# Run full experiment with hyperparameter optimization  
python3 empc_experiment.py

# Use as benchmark in nd framework
python3 run_nd_experiment.py --function empc --dimensions 2
```

## 📁 Output Files

All experiments save results to:
- `*_results.txt` - Detailed performance metrics
- Console output with real-time progress
- Goal achievement assessment (✅/❌)

## 🛠️ Troubleshooting

### Common Issues:
1. **Import errors**: Install required packages
2. **Low acceptance rate**: Experiment uses adaptive domain sizing
3. **Poor performance**: Try advanced optimization with more trials

### Performance Tips:
1. Increase training data for better coverage
2. Use composite kernels (Linear+RBF) for piecewise functions
3. Run more Optuna trials for better hyperparameters
4. Check domain coverage and data quality

## 📊 Integration with Your Workflow

The eMPC function is now integrated as:
1. **Benchmark function** in `run_nd_experiment.py`  
2. **Standalone experiments** in dedicated run files
3. **Function library** in `funcs.py` with helper utilities
4. **Metrics** include `max_ae()` for goal tracking

You can use any of these approaches depending on your needs and available packages.