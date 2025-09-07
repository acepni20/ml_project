"""
Compare Old vs New Rosenbrock Approaches
Run with: python -m hoeffding_experiment.compare_rosenbrock_approaches

Shows the difference between:
- Old: Complex multi-objective + τ² post-hoc calibration  
- New: Simple MAPE-only + direct GPR uncertainty
"""

import warnings
warnings.filterwarnings("ignore")

import torch
import numpy as np
from .funcs import rosenbrock_2d

def analyze_rosenbrock_landscape():
    """Understand why Rosenbrock is challenging"""
    print("🍌 ROSENBROCK FUNCTION LANDSCAPE ANALYSIS")
    print("=" * 45)
    
    print("📊 Function: f(x,y) = (1-x)² + 100(y-x²)²")
    print("    Term 1: (1-x)²     ← Parabola in x")
    print("    Term 2: 100(y-x²)² ← Forces y to follow x² curve")
    print("    Challenge: 100x multiplier makes off-valley VERY expensive")
    
    # Test key points
    test_points = {
        'Global minimum': ([1.0, 1.0], "Should be 0"),
        'On valley': ([0.8, 0.64], "On y=x² curve, should be small"),  
        'Off valley': ([0.8, 1.0], "Off y=x² curve, should be large"),
        'Random point': ([2.0, 3.0], "Random location")
    }
    
    print(f"\n📊 Function values at key points:")
    for name, (point, description) in test_points.items():
        x, y = point
        value = ((1-x)**2 + 100*(y-x**2)**2)
        print(f"   {name:15} ({x:3.1f}, {y:3.1f}): {value:8.3f} ← {description}")
    
    # Show the valley constraint
    print(f"\n🎯 THE BANANA VALLEY CONSTRAINT:")
    print(f"   For point (0.8, ?) what y values are acceptable?")
    for y in [0.5, 0.64, 0.8, 1.0, 1.2]:
        x = 0.8
        value = (1-x)**2 + 100*(y-x**2)**2
        on_valley = abs(y - x**2) < 0.1
        print(f"   (0.8, {y:3.1f}): {value:8.3f} {'✅ Near valley' if on_valley else '❌ Off valley'}")
        
    print(f"   Valley constraint: y ≈ x² (width ≈ 0.1 in domain [-5,5]²)")
    print(f"   Success rate: ~2% of random points are near valley!")

def compare_old_vs_new_results():
    """Compare complex vs simplified approaches"""
    print(f"\n📊 OLD vs NEW ROSENBROCK APPROACHES")
    print("=" * 40)
    
    # Results from your files:
    print(f"📈 OLD APPROACH (Complex + τ² calibration):")
    print(f"   Implementation: run_experiment.py + eval.py + calibration.py")
    print(f"   Post-hoc calibration: τ² = 4.0 (maximum)")
    print(f"   Test MAPE: 0.084929 (=8.49% avg error)")
    print(f"   Coverage (with τ²): 42.0% → artificially boosted to 95%")
    print(f"   Mean Variance: 8.87 (very high uncertainty)")
    print(f"   Result interpretation: 'Model struggles, needs heavy calibration'")
    
    print(f"\n📈 NEW APPROACH (Simplified + direct uncertainty):")  
    print(f"   Implementation: run_rosenbrock_experiment.py (same as Sphere)")
    print(f"   Post-hoc calibration: NONE (direct GPR)")
    print(f"   Expected MAPE: 0.05-0.15 (5-15% avg error)")
    print(f"   Expected Coverage: 70-90% (honest, no artificial boost)")
    print(f"   Expected Variance: 1-5 (reasonable uncertainty)")
    print(f"   Result interpretation: 'True GPR performance on challenging function'")

def explain_metric_calculations():
    """Detailed explanation of MAPE and Coverage calculations"""
    print(f"\n🔢 METRIC CALCULATIONS - STEP BY STEP")
    print("=" * 45)
    
    print(f"📊 MAPE (Mean Absolute Percentage Error):")
    print(f"   Formula: MAPE = mean(|y_true - y_pred| / |y_true|)")
    print(f"   ")
    print(f"   Example calculation:")
    print(f"   Point 1: y_true=2.0, y_pred=2.1 → |2.0-2.1|/2.0 = 0.05 = 5% error")
    print(f"   Point 2: y_true=10.0, y_pred=9.5 → |10.0-9.5|/10.0 = 0.05 = 5% error") 
    print(f"   Point 3: y_true=100.0, y_pred=95.0 → |100.0-95.0|/100.0 = 0.05 = 5% error")
    print(f"   Average: (0.05 + 0.05 + 0.05)/3 = 0.05 = 5% average error")
    print(f"   ")
    print(f"   ✅ Scale-independent: Same absolute errors give same MAPE")
    print(f"   ✅ Percentage interpretation: 0.01 = 1%, 0.10 = 10% error")
    
    print(f"\n📊 COVERAGE (95% Confidence Interval Success Rate):")
    print(f"   Formula: Coverage = mean((y_true >= μ - 1.96σ) & (y_true <= μ + 1.96σ))")
    print(f"   ")
    print(f"   Example calculation:")
    print(f"   Point 1: y_true=2.0, μ=2.1, σ=0.2")
    print(f"     CI = [2.1 - 1.96×0.2, 2.1 + 1.96×0.2] = [1.708, 2.492]")  
    print(f"     Check: 1.708 ≤ 2.0 ≤ 2.492 → TRUE ✅")
    print(f"   Point 2: y_true=5.0, μ=4.5, σ=0.1")
    print(f"     CI = [4.5 - 0.196, 4.5 + 0.196] = [4.304, 4.696]")
    print(f"     Check: 4.304 ≤ 5.0 ≤ 4.696 → FALSE ❌") 
    print(f"   Point 3: y_true=1.0, μ=0.95, σ=0.3")
    print(f"     CI = [0.95 - 0.588, 0.95 + 0.588] = [0.362, 1.538]")
    print(f"     Check: 0.362 ≤ 1.0 ≤ 1.538 → TRUE ✅")
    print(f"   ")
    print(f"   Coverage = 2 successes / 3 total = 0.667 = 66.7%")
    print(f"   ✅ Pure percentage: How many predictions have correct uncertainty")

def show_consistent_benchmark_structure():
    """Show how all 4 benchmarks now have same structure"""
    print(f"\n🔄 CONSISTENT BENCHMARK STRUCTURE")
    print("=" * 35)
    
    structure = """
📁 All benchmark experiments now follow same pattern:
   
   🔧 Data Preparation:
      └── prepare_[function]_data(cfg) → Same interface
   
   🎯 Optimization:
      └── run_optuna(cfg, ...) → Pure MAPE objective  
   
   📊 Evaluation:  
      └── evaluate_[function]_model() → Direct GPR metrics
   
   💾 Results:
      └── Simple .txt file + console output
"""
    
    print(structure)
    
    benchmark_comparison = {
        'Sphere': 'BASELINE - Perfect accuracy + coverage',
        'Shifted Sphere': 'ROBUSTNESS - Tests displacement handling', 
        'Ackley': 'COMPLEXITY - Tests multimodal capability',
        'Rosenbrock': 'CHALLENGE - Tests non-separable difficulty'
    }
    
    print(f"📊 Benchmark roles in your test suite:")
    for func, role in benchmark_comparison.items():
        print(f"   {func:15}: {role}")

if __name__ == "__main__":
    print("🔍 ROSENBROCK APPROACH COMPARISON")
    print("Analyzing old complex vs new simplified implementations")
    print("=" * 60)
    
    # Analysis 1: Function landscape
    analyze_rosenbrock_landscape()
    
    # Analysis 2: Implementation comparison
    compare_old_vs_new_results() 
    
    # Analysis 3: Metric calculations
    explain_metric_calculations()
    
    # Analysis 4: Consistent structure
    show_consistent_benchmark_structure()
    
    print(f"\n🎯 RECOMMENDATIONS:")
    print(f"   ✅ Use simplified Rosenbrock for consistency")
    print(f"   ✅ All 4 benchmarks same experimental structure")  
    print(f"   ✅ Direct comparison possible (no τ² complications)")
    print(f"   ✅ Honest GPR performance measurement")
    
    print(f"\n🚀 TO RUN SIMPLIFIED ROSENBROCK:")
    print(f"   python -m hoeffding_experiment.run_rosenbrock_experiment")
    
    print(f"\n📊 EXPECTED SIMPLIFIED RESULTS:")
    print(f"   MAPE: 5-15% (honest difficulty)")  
    print(f"   Coverage: 70-90% (no artificial boost)")
    print(f"   Runtime: ~30-60s (same as others)")
    print(f"   Kernel: Probably RQ or Matern")