#!/bin/bash
# eMPC GPR Learning - Quick Start Script
# Goal: Learn from eMPC with Max Absolute Error <= 0.05

echo "🚀 eMPC GPR Learning - Quick Start"
echo "=================================="
echo "🎯 Goal: Maximum Absolute Error <= 0.05"
echo ""

# Check if Python packages are available
echo "📦 Checking package availability..."
python3 -c "import numpy; print('✅ numpy available')" 2>/dev/null || echo "❌ numpy needed"
python3 -c "import torch; print('✅ torch available')" 2>/dev/null || echo "❌ torch needed" 
python3 -c "import gpytorch; print('✅ gpytorch available')" 2>/dev/null || echo "❌ gpytorch needed"
python3 -c "import optuna; print('✅ optuna available')" 2>/dev/null || echo "❌ optuna needed"
python3 -c "import sklearn; print('✅ sklearn available')" 2>/dev/null || echo "❌ sklearn needed"

echo ""
echo "🔧 Installation (if packages missing):"
echo "   pip3 install numpy torch gpytorch optuna scikit-learn matplotlib"
echo ""

echo "🧪 Available Experiments:"
echo "1. Test eMPC sampling:     python3 test_empc_sampling.py"
echo "2. Simple experiment:      python3 run_empc_simple.py"  
echo "3. Comprehensive:          python3 run_empc_experiment.py"
echo "4. Advanced optimization:  python3 empc_experiment.py"
echo "5. Framework integration:  python3 run_nd_experiment.py -f empc -d 2"
echo ""

echo "📚 Documentation:"
echo "- Setup guide:     EMPC_SETUP_GUIDE.md"
echo "- Solution summary: SOLUTION_SUMMARY.md"
echo ""

# Try to run a test
echo "🧪 Running quick test..."
python3 test_empc_sampling.py