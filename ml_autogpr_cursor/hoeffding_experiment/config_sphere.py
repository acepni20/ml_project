"""
Optimized Configuration for Sphere Function Experiments
Designed for MateBook D15 hardware constraints
"""

from dataclasses import dataclass

@dataclass
class SphereConfig:
    """Lightweight config optimized for Sphere function testing"""
    
    # Hardware settings
    device_str: str = "cpu"  # MateBook D15 doesn't need GPU
    seed: int = 42
    
    # PHASE 1: Learning/Testing (2-3 minutes)
    N_TRAIN_PHASE1: int = 100
    N_VAL_PHASE1: int = 50
    N_TEST_PHASE1: int = 200
    n_trials_PHASE1: int = 20
    
    # PHASE 2: Standard (5-8 minutes)  
    N_TRAIN_PHASE2: int = 200
    N_VAL_PHASE2: int = 100
    N_TEST_PHASE2: int = 400
    n_trials_PHASE2: int = 30
    
    # PHASE 3: Full (10-15 minutes)
    N_TRAIN_PHASE3: int = 300
    N_VAL_PHASE3: int = 150
    N_TEST_PHASE3: int = 600
    N_trials_PHASE3: int = 50
    
    # Current active phase (change this to scale up)
    CURRENT_PHASE: int = 1
    
    @property
    def N_TRAIN(self):
        return [self.N_TRAIN_PHASE1, self.N_TRAIN_PHASE2, self.N_TRAIN_PHASE3][self.CURRENT_PHASE - 1]
    
    @property
    def N_VAL(self):
        return [self.N_VAL_PHASE1, self.N_VAL_PHASE2, self.N_VAL_PHASE3][self.CURRENT_PHASE - 1]
        
    @property 
    def N_TEST(self):
        return [self.N_TEST_PHASE1, self.N_TEST_PHASE2, self.N_TEST_PHASE3][self.CURRENT_PHASE - 1]
        
    @property
    def n_trials(self):
        return [self.n_trials_PHASE1, self.n_trials_PHASE2, self.N_trials_PHASE3][self.CURRENT_PHASE - 1]
    
    # Domain settings (optimized for Sphere)
    TRAIN_MIN: float = -3.0  # Smaller domain than Rosenbrock
    TRAIN_MAX: float = 3.0   # Sphere is well-behaved in [-3,3]
    TEST_MIN: float = -3.0
    TEST_MAX: float = 3.0
    
    # Noise settings
    train_data_noise: float = 0.0  # Start deterministic
    noise_lower_bound: float = 0.01  # Lower than Rosenbrock (Sphere is smoother)
    
    # Objective function weights (optimized for simple functions)
    w_mape: float = 1.0   # Reduced from 2.0 (Sphere has low MAPE naturally)
    w_cov: float = 30.0   # Reduced from 50.0 (easier to achieve coverage)
    w_var: float = 0.1    # Reduced from 0.15 (less variance penalty needed)
    
    # Target settings
    coverage_target: float = 0.95
    var_cap: float = 1.0  # Lower cap for simpler function
    
    def get_phase_info(self):
        """Get current phase information"""
        phases = {
            1: "Learning Phase - Small & Fast",
            2: "Standard Phase - Balanced", 
            3: "Full Phase - Research Quality"
        }
        return phases.get(self.CURRENT_PHASE, "Unknown Phase")
        
    def estimate_runtime(self):
        """Estimate runtime for current configuration"""
        total_points = self.N_TRAIN + self.N_VAL + self.N_TEST
        base_time = total_points * self.n_trials * 0.002  # Sphere is 2x faster than Rosenbrock
        
        if self.CURRENT_PHASE == 1:
            return base_time * 0.5  # Extra speedup for learning phase
        elif self.CURRENT_PHASE == 2:
            return base_time
        else:
            return base_time * 1.5  # More careful optimization
            
    def print_config_summary(self):
        """Print current configuration summary"""
        runtime_est = self.estimate_runtime()
        print(f"📋 CONFIGURATION SUMMARY")
        print(f"   Phase: {self.CURRENT_PHASE} ({self.get_phase_info()})")
        print(f"   Dataset: {self.N_TRAIN}/{self.N_VAL}/{self.N_TEST} (Train/Val/Test)")
        print(f"   Trials: {self.n_trials}")
        print(f"   Domain: [{self.TRAIN_MIN}, {self.TRAIN_MAX}]²") 
        print(f"   Est. Runtime: {runtime_est:.0f}s ({runtime_est/60:.1f} min)")
        print(f"   Memory: ~{(self.N_TRAIN + self.N_VAL + self.N_TEST) * 16 / 1024:.0f}KB")

# Quick usage example
if __name__ == "__main__":
    cfg = SphereConfig()
    cfg.print_config_summary()
    
    print(f"\n💡 USAGE TIPS:")
    print(f"   - Start with CURRENT_PHASE = 1")
    print(f"   - Change to CURRENT_PHASE = 2 after success")  
    print(f"   - Use CURRENT_PHASE = 3 for final results")
    print(f"\n🔄 TO CHANGE PHASE:")
    print(f"   cfg = SphereConfig()")
    print(f"   cfg.CURRENT_PHASE = 2  # Scale up")