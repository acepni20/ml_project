"""
eMPC Rejection Sampling for Smart Training Point Selection

Since eMPC functions often have narrow interesting domains, rejection sampling
helps focus training points in the most informative regions, improving GPR
learning efficiency and reducing overfitting.
"""
import torch
import numpy as np
from .funcs import empc_di_easier_2d
from typing import Tuple, Optional

def empc_rejection_sampling_2d(
    n_samples: int, 
    bounds_min: float = -5.0, 
    bounds_max: float = 5.0,
    value_threshold_percentile: float = 0.7,
    max_attempts: int = 100000,
    seed: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Smart rejection sampling for eMPC function training points
    
    Strategy: Sample points preferentially from regions where eMPC function
    values are above a certain percentile (more interesting/informative regions)
    
    Args:
        n_samples: Number of samples to generate
        bounds_min: Lower bound for sampling domain
        bounds_max: Upper bound for sampling domain  
        value_threshold_percentile: Focus on regions above this percentile (0.7 = focus on upper 30%)
        max_attempts: Maximum attempts to prevent infinite loops
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (sample_points, function_values)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    # Step 1: Generate a large reference sample to understand function distribution
    print(f"📊 Analyzing eMPC function distribution for smart sampling...")
    reference_size = min(10000, max_attempts // 10)
    ref_points = torch.rand(reference_size, 2) * (bounds_max - bounds_min) + bounds_min
    ref_values = empc_di_easier_2d(ref_points)
    
    # Step 2: Determine threshold value based on percentile
    threshold_value = torch.quantile(ref_values, value_threshold_percentile)
    print(f"   Threshold value (p{value_threshold_percentile*100:.0f}): {threshold_value:.4f}")
    
    # Step 3: Rejection sampling focusing on high-value regions
    samples_x = []
    samples_y = []
    attempts = 0
    
    print(f"🎯 Starting rejection sampling for {n_samples} points...")
    
    while len(samples_x) < n_samples and attempts < max_attempts:
        # Generate batch of candidate points
        batch_size = min(1000, n_samples * 3)  # Generate more candidates per iteration
        candidates = torch.rand(batch_size, 2) * (bounds_max - bounds_min) + bounds_min
        candidate_values = empc_di_easier_2d(candidates)
        
        # Accept points above threshold
        accept_mask = candidate_values >= threshold_value
        accepted_points = candidates[accept_mask]
        accepted_values = candidate_values[accept_mask]
        
        # Add accepted points to our sample set
        for i in range(len(accepted_points)):
            if len(samples_x) >= n_samples:
                break
            samples_x.append(accepted_points[i])
            samples_y.append(accepted_values[i])
        
        attempts += batch_size
        
        # Progress update
        if len(samples_x) % 100 == 0 or len(samples_x) >= n_samples:
            acceptance_rate = len(samples_x) / attempts if attempts > 0 else 0
            print(f"   Progress: {len(samples_x)}/{n_samples} points, "
                  f"acceptance rate: {acceptance_rate:.2%}")
    
    if len(samples_x) < n_samples:
        print(f"⚠️  Warning: Only found {len(samples_x)}/{n_samples} points above threshold")
        print(f"   Consider lowering threshold_percentile or increasing max_attempts")
        
        # Fill remaining with best available points from reference
        remaining = n_samples - len(samples_x)
        sorted_indices = torch.argsort(ref_values, descending=True)
        best_remaining = ref_points[sorted_indices[:remaining]]
        best_remaining_values = ref_values[sorted_indices[:remaining]]
        
        for i in range(remaining):
            samples_x.append(best_remaining[i])
            samples_y.append(best_remaining_values[i])
        
        print(f"   ✅ Filled remaining {remaining} points with best available samples")
    
    # Convert to tensors
    sample_points = torch.stack(samples_x)
    sample_values = torch.stack(samples_y)
    
    print(f"✅ Rejection sampling completed:")
    print(f"   Generated {len(sample_points)} points")
    print(f"   Value range: [{sample_values.min():.4f}, {sample_values.max():.4f}]")
    print(f"   Mean value: {sample_values.mean():.4f} (vs reference: {ref_values.mean():.4f})")
    print(f"   Acceptance rate: {len(samples_x) / attempts:.2%}")
    
    return sample_points, sample_values

def empc_adaptive_sampling_2d(
    n_samples: int,
    bounds_min: float = -5.0,
    bounds_max: float = 5.0,
    gradient_threshold: float = 0.1,
    seed: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Adaptive sampling focusing on regions with high gradients (more complex regions)
    
    Args:
        n_samples: Number of samples to generate
        bounds_min: Lower bound for sampling domain
        bounds_max: Upper bound for sampling domain
        gradient_threshold: Focus on regions above this gradient magnitude
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (sample_points, function_values)
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    print(f"🎯 Adaptive sampling based on eMPC function gradients...")
    
    # Generate grid for gradient analysis
    n_grid = 100
    x_grid = torch.linspace(bounds_min, bounds_max, n_grid)
    y_grid = torch.linspace(bounds_min, bounds_max, n_grid)
    X, Y = torch.meshgrid(x_grid, y_grid, indexing='xy')
    grid_points = torch.stack([X.flatten(), Y.flatten()], dim=1)
    
    # Compute function values on grid
    grid_values = empc_di_easier_2d(grid_points).reshape(n_grid, n_grid)
    
    # Compute gradients using finite differences
    grad_x = torch.zeros_like(grid_values)
    grad_y = torch.zeros_like(grid_values)
    
    grad_x[1:-1, :] = (grid_values[2:, :] - grid_values[:-2, :]) / 2
    grad_y[:, 1:-1] = (grid_values[:, 2:] - grid_values[:, :-2]) / 2
    
    # Gradient magnitude
    grad_magnitude = torch.sqrt(grad_x**2 + grad_y**2)
    
    # Find high-gradient regions
    high_grad_mask = grad_magnitude >= torch.quantile(grad_magnitude.flatten(), 1.0 - gradient_threshold)
    
    # Extract coordinates of high-gradient regions
    high_grad_indices = torch.where(high_grad_mask)
    high_grad_coords = torch.stack([
        X[high_grad_indices], 
        Y[high_grad_indices]
    ], dim=1)
    
    print(f"   Found {len(high_grad_coords)} high-gradient regions")
    
    # Sample points around high-gradient regions
    samples_x = []
    samples_y = []
    
    while len(samples_x) < n_samples:
        if len(high_grad_coords) > 0:
            # Sample near high-gradient points with some noise
            idx = torch.randint(0, len(high_grad_coords), (1,))
            base_point = high_grad_coords[idx].squeeze()
            
            # Add Gaussian noise around the base point
            noise_scale = (bounds_max - bounds_min) * 0.05  # 5% of domain width
            sample_point = base_point + torch.randn(2) * noise_scale
            
            # Clip to bounds
            sample_point = torch.clamp(sample_point, bounds_min, bounds_max)
        else:
            # Fallback to random sampling
            sample_point = torch.rand(2) * (bounds_max - bounds_min) + bounds_min
        
        sample_value = empc_di_easier_2d(sample_point.unsqueeze(0)).squeeze()
        
        samples_x.append(sample_point)
        samples_y.append(sample_value)
    
    sample_points = torch.stack(samples_x)
    sample_values = torch.stack(samples_y)
    
    print(f"✅ Adaptive sampling completed:")
    print(f"   Generated {len(sample_points)} points")
    print(f"   Value range: [{sample_values.min():.4f}, {sample_values.max():.4f}]")
    
    return sample_points, sample_values

def empc_mixed_sampling_2d(
    n_samples: int,
    bounds_min: float = -5.0,
    bounds_max: float = 5.0,
    rejection_ratio: float = 0.7,
    adaptive_ratio: float = 0.2,
    random_ratio: float = 0.1,
    seed: Optional[int] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Mixed sampling strategy combining rejection, adaptive, and random sampling
    
    Args:
        n_samples: Total number of samples
        bounds_min, bounds_max: Domain bounds
        rejection_ratio: Fraction using rejection sampling
        adaptive_ratio: Fraction using adaptive sampling  
        random_ratio: Fraction using random sampling
        seed: Random seed
    
    Returns:
        Tuple of (sample_points, function_values)
    """
    assert abs(rejection_ratio + adaptive_ratio + random_ratio - 1.0) < 1e-6, \
        "Sampling ratios must sum to 1.0"
    
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    print(f"🎯 Mixed sampling strategy:")
    print(f"   {rejection_ratio*100:.0f}% rejection sampling (high-value regions)")
    print(f"   {adaptive_ratio*100:.0f}% adaptive sampling (high-gradient regions)")
    print(f"   {random_ratio*100:.0f}% random sampling (exploration)")
    
    all_points = []
    all_values = []
    
    # Rejection sampling portion
    n_rejection = int(n_samples * rejection_ratio)
    if n_rejection > 0:
        rej_points, rej_values = empc_rejection_sampling_2d(
            n_rejection, bounds_min, bounds_max, seed=seed
        )
        all_points.append(rej_points)
        all_values.append(rej_values)
    
    # Adaptive sampling portion
    n_adaptive = int(n_samples * adaptive_ratio)
    if n_adaptive > 0:
        adapt_points, adapt_values = empc_adaptive_sampling_2d(
            n_adaptive, bounds_min, bounds_max, seed=seed+1 if seed else None
        )
        all_points.append(adapt_points)
        all_values.append(adapt_values)
    
    # Random sampling portion (for exploration)
    n_random = n_samples - n_rejection - n_adaptive  # Ensure exact total
    if n_random > 0:
        print(f"🎲 Adding {n_random} random samples for exploration...")
        rand_points = torch.rand(n_random, 2) * (bounds_max - bounds_min) + bounds_min
        rand_values = empc_di_easier_2d(rand_points)
        all_points.append(rand_points)
        all_values.append(rand_values)
    
    # Combine all samples
    final_points = torch.cat(all_points, dim=0)
    final_values = torch.cat(all_values, dim=0)
    
    # Shuffle to mix different sampling types
    shuffle_idx = torch.randperm(len(final_points))
    final_points = final_points[shuffle_idx]
    final_values = final_values[shuffle_idx]
    
    print(f"✅ Mixed sampling completed:")
    print(f"   Total points: {len(final_points)}")
    print(f"   Value range: [{final_values.min():.4f}, {final_values.max():.4f}]")
    print(f"   Mean value: {final_values.mean():.4f}")
    
    return final_points, final_values