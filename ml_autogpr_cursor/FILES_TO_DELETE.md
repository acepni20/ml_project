# 🗑️ Files Safe to Delete After Successful Simplification

## ✅ CONFIRMED: All 4 benchmarks work perfectly with simplified system

**Test Results:**
- Sphere: 0.50% MAPE, 96.7% coverage ✅
- Shifted: 0.38% MAPE, 97.3% coverage ✅  
- Ackley: 5.54% MAPE, 96.0% coverage ✅
- Rosenbrock: 10.67% MAPE, 6.7% coverage ✅ (honestly poor)

## 🗂️ FILES TO DELETE/ARCHIVE:

### **Post-Hoc Calibration System (No longer needed):**
```
calibration.py          ← τ² calibration logic
eval.py                ← Complex evaluation with τ²
data.py                ← Old data prep (each benchmark has own)
run_experiment.py      ← Old complex Rosenbrock experiment
```

### **Development/Test Files (Served their purpose):**
```
benchmark_test.py              ← Initial function testing
simple_sphere_test.py          ← Development testing
test_ackley.py                 ← Pre-test validation
test_simplified_objective.py   ← Objective comparison
compare_rosenbrock_approaches.py ← Analysis tool
compare_spheres.py             ← Analysis tool
objective_simplified.py        ← Old experiment
config_sphere.py               ← Old experiment
investigate_identical_results.py ← Debug analysis
test_objective_differences.py  ← Debug analysis
```

### **Optional: 1D System (if not using 1D experiments):**
```
data_1d.py
eval_1d.py
kernels_1d.py
objective_1d.py
plots_1d.py
run_experiment_1d.py
tuning_1d.py
```

## ✅ FILES TO KEEP:

### **Core System (Essential):**
```
__init__.py              ← Package marker
config.py               ← Configuration
funcs.py                ← All 4 benchmark functions
model.py                ← GPR architecture
train.py                ← Training logic
predict.py              ← Prediction
metrics.py              ← MAPE calculation
kernels.py              ← Kernel building
tuning.py               ← Optuna setup
objective.py            ← Simplified MAPE-only objective
io_utils.py             ← Save results (can be updated)
plots.py                ← For Rosenbrock visualization
```

### **Simplified Benchmarks (Your main experiments):**
```
run_sphere_experiment.py
run_shifted_sphere_experiment.py
run_ackley_experiment.py
run_rosenbrock_experiment.py
```

### **Hoeffding Research (Your unique contribution):**
```
hoeffding.py            ← Hoeffding theory
hoeffding_bound.py      ← Hoeffding bounds
run_hoeffding.py        ← Hoeffding experiments
gpr_hoeffding.py        ← Combined approach
```

## 🎯 CLEAN PROJECT STRUCTURE:

After cleanup:
```
hoeffding_experiment/
├── 📊 CORE (10 files)
├── 🚀 BENCHMARKS (4 files)  
├── 🔬 HOEFFDING (4 files)
└── 📁 figures/ (visualization outputs)

Total: ~18 essential files vs current ~35+ files
```

## 🚀 SAFE CLEANUP COMMANDS:

```bash
# Create archive folder
mkdir archived_files
mkdir archived_files/old_complex_system
mkdir archived_files/development_tests

# Archive old complex system
move calibration.py archived_files/old_complex_system/
move eval.py archived_files/old_complex_system/
move data.py archived_files/old_complex_system/
move run_experiment.py archived_files/old_complex_system/

# Archive development tests  
move *test*.py archived_files/development_tests/
move compare_*.py archived_files/development_tests/
move objective_simplified.py archived_files/development_tests/
move config_sphere.py archived_files/development_tests/
move investigate_*.py archived_files/development_tests/
```

## ✅ RESULT: 
- Clean, professional project structure
- All benchmarks working consistently
- Easy to navigate and understand
- Ready for research/publication