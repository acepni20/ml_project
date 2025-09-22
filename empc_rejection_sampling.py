#!/usr/bin/env python3

import numpy as np
import torch
from .funcs import empc_nd
from .config import Config

def rejection_sampling_empc(n_samples, domain_min=-5.0, domain_max=5.0, max_attempts=None, seed=42):
    """
    Generate training data using proper rejection sampling
    
    Args:
        n_samples: Number of valid samples needed
        domain_min/max: Full domain to sample from (no cheating!)
        max_attempts: Maximum attempts before giving up (prevents infinite loops)
        seed: Random seed for reproducibility
    
    Returns:
        valid_x: Array of valid input points [n_samples, 2]
        valid_y: Array of valid outputs [n_samples]
        stats: Dictionary with sampling statistics
    """
    np.random.seed(seed)
    
    valid_x = []
    valid_y = []
    attempts = 0
    max_attempts = max_attempts or (n_samples * 20)  # Reasonable upper bound
    
    print(f"🎯 Rejection sampling: Need {n_samples} valid points from domain [{domain_min}, {domain_max}]")
    
    while len(valid_x) < n_samples and attempts < max_attempts:
        # Sample random point from FULL domain (no cheating!)
        candidate_x = np.random.uniform(domain_min, domain_max, (1, 2))
        
        # Evaluate eMPC function
        try:
            candidate_y = empc_nd(candidate_x)
            
            # Accept if valid (not NaN)
            if not np.isnan(candidate_y[0]):
                valid_x.append(candidate_x[0])
                valid_y.append(candidate_y[0])
                
                # Progress update
                if len(valid_x) % 100 == 0:
                    acceptance_rate = len(valid_x) / attempts * 100
                    print(f"   Progress: {len(valid_x)}/{n_samples} valid points ({acceptance_rate:.1f}% acceptance)")
            
        except Exception as e:
            # Invalid point - reject
            pass
        
        attempts += 1
    
    # Check if we succeeded
    if len(valid_x) < n_samples:
        print(f"⚠️  Warning: Only found {len(valid_x)}/{n_samples} valid points after {attempts} attempts")
    
    # Calculate statistics
    final_acceptance_rate = len(valid_x) / attempts * 100 if attempts > 0 else 0
    
    stats = {
        'requested_samples': n_samples,
        'valid_samples': len(valid_x),
        'total_attempts': attempts,
        'acceptance_rate': final_acceptance_rate,
        'domain_min': domain_min,
        'domain_max': domain_max
    }
    
    print(f"✅ Rejection sampling complete:")
    print(f"   Valid samples: {len(valid_x)}/{n_samples}")
    print(f"   Total attempts: {attempts}")
    print(f"   Acceptance rate: {final_acceptance_rate:.1f}%")
    
    return np.array(valid_x), np.array(valid_y), stats

def adaptive_rejection_sampling(n_samples, initial_domain=5.0, seed=42):
    """
    Adaptive rejection sampling that starts wide and narrows domain if needed
    
    This is a compromise: starts fair but adapts if acceptance rate is too low
    """
    np.random.seed(seed)
    
    domains_to_try = [
        (initial_domain, f"Full domain [-{initial_domain}, {initial_domain}]"),
        (4.0, "Reduced domain [-4, 4]"),
        (3.0, "Smaller domain [-3, 3]"),
        (2.0, "Minimal domain [-2, 2]")
    ]
    
    for domain_size, description in domains_to_try:
        print(f"\n🔄 Trying {description}...")
        
        # Quick test: sample 100 points to estimate acceptance rate
        test_x, test_y, test_stats = rejection_sampling_empc(
            n_samples=100, 
            domain_min=-domain_size, 
            domain_max=domain_size,
            max_attempts=2000,
            seed=seed
        )
        
        acceptance_rate = test_stats['acceptance_rate']
        
        if acceptance_rate >= 20.0:  # Reasonable acceptance rate
            print(f"✅ Good acceptance rate ({acceptance_rate:.1f}%), using this domain for full sampling")
            
            # Generate full dataset
            final_x, final_y, final_stats = rejection_sampling_empc(
                n_samples=n_samples,
                domain_min=-domain_size,
                domain_max=domain_size,
                max_attempts=n_samples * 10,
                seed=seed
            )
            
            return final_x, final_y, final_stats
        else:
            print(f"❌ Low acceptance rate ({acceptance_rate:.1f}%), trying smaller domain...")
    
    # If all domains fail, use the smallest one anyway
    print("⚠️  All domains have low acceptance rates, using minimal domain [-2, 2]")
    return rejection_sampling_empc(n_samples, -2.0, 2.0, max_attempts=n_samples*20, seed=seed)

def empc_experiment():
    """
    Run eMPC experiment with fair rejection sampling (no CSV cheating)
    """
    print("🚀 Fair eMPC Experiment (No Cheating!)")
    print("=" * 50)
    
    cfg = Config()
    
    # Generate training data with rejection sampling
    print("📊 Generating training data...")
    train_x, train_y, train_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_TRAIN,
        initial_domain=5.0,  # Start with full domain
        seed=cfg.seed
    )
    
    # Generate validation data
    print("\n📊 Generating validation data...")
    val_x, val_y, val_stats = adaptive_rejection_sampling(
        n_samples=cfg.N_VAL,
        initial_domain=5.0,
        seed=cfg.seed + 1  # Different seed for validation
    )
    
    # Convert to tensors
    train_x_tensor = torch.tensor(train_x, dtype=torch.float32)
    train_y_tensor = torch.tensor(train_y, dtype=torch.float32)
    val_x_tensor = torch.tensor(val_x, dtype=torch.float32)
    val_y_tensor = torch.tensor(val_y, dtype=torch.float32)
    
    print(f"\n📋 Final dataset summary:")
    print(f"   Training: {len(train_x)} points (acceptance: {train_stats['acceptance_rate']:.1f}%)")
    print(f"   Validation: {len(val_x)} points (acceptance: {val_stats['acceptance_rate']:.1f}%)")
    print(f"   Control range: [{min(train_y.min(), val_y.min()):.4f}, {max(train_y.max(), val_y.max()):.4f}]")
    
    return train_x_tensor, train_y_tensor, val_x_tensor, val_y_tensor, train_stats, val_stats

def main():
    """Test rejection sampling"""
    empc_experiment()

if __name__ == "__main__":
    main()
