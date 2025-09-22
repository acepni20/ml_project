"""
eMPC Rejection Sampling for GPR training data generation
Generates training samples with specific properties for eMPC applications
"""

import numpy as np
import torch
from typing import Tuple, List, Optional
from .funcs import get_function_by_name

class eMPCRejectionSampler:
    """
    Rejection sampling for eMPC-oriented GPR training data
    Focuses on generating samples in regions relevant for control applications
    """
    
    def __init__(self, function_name: str, dimensions: int = 2):
        self.function_name = function_name
        self.dimensions = dimensions
        self.target_function = get_function_by_name(function_name)
        
        # eMPC-specific sampling parameters
        self.control_regions = []  # Regions where control is active
        self.stability_regions = []  # Regions where system should be stable
        
    def add_control_region(self, center: np.ndarray, radius: float, weight: float = 1.0):
        """Add a control-relevant region for focused sampling"""
        self.control_regions.append({
            'center': center,
            'radius': radius,
            'weight': weight
        })
    
    def add_stability_region(self, bounds: List[Tuple[float, float]], weight: float = 1.0):
        """Add a stability region where good control performance is critical"""
        self.stability_regions.append({
            'bounds': bounds,
            'weight': weight
        })
    
    def is_in_control_region(self, x: np.ndarray) -> Tuple[bool, float]:
        """Check if point is in any control region and return importance weight"""
        max_weight = 1.0
        in_region = False
        
        for region in self.control_regions:
            distance = np.linalg.norm(x - region['center'])
            if distance <= region['radius']:
                in_region = True
                max_weight = max(max_weight, region['weight'])
        
        return in_region, max_weight
    
    def is_in_stability_region(self, x: np.ndarray) -> Tuple[bool, float]:
        """Check if point is in stability region"""
        for region in self.stability_regions:
            in_bounds = True
            for i, (low, high) in enumerate(region['bounds']):
                if not (low <= x[i] <= high):
                    in_bounds = False
                    break
            if in_bounds:
                return True, region['weight']
        
        return False, 1.0
    
    def sample_importance_weighted(self, n_samples: int, bounds: List[Tuple[float, float]], 
                                 max_ae_threshold: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate importance-weighted samples for eMPC applications
        """
        samples_x = []
        samples_y = []
        attempts = 0
        max_attempts = n_samples * 10  # Prevent infinite loops
        
        while len(samples_x) < n_samples and attempts < max_attempts:
            attempts += 1
            
            # Generate candidate sample
            x_candidate = np.array([
                np.random.uniform(low, high) 
                for low, high in bounds
            ])
            
            # Calculate function value
            y_candidate = self.target_function(x_candidate)
            
            # Check importance conditions
            accept = True
            importance_weight = 1.0
            
            # Control region importance
            in_control, control_weight = self.is_in_control_region(x_candidate)
            if in_control:
                importance_weight *= control_weight
            
            # Stability region importance
            in_stability, stability_weight = self.is_in_stability_region(x_candidate)
            if in_stability:
                importance_weight *= stability_weight
            
            # Max absolute error threshold (for gradient regions)
            if max_ae_threshold is not None:
                # Estimate local gradient (simple finite difference)
                gradient_norm = self._estimate_gradient_norm(x_candidate, bounds)
                if gradient_norm < max_ae_threshold:
                    importance_weight *= 0.5  # Lower importance for flat regions
            
            # Acceptance probability based on importance weight
            if np.random.random() < min(1.0, importance_weight / 3.0):  # Normalize by max expected weight
                samples_x.append(x_candidate)
                samples_y.append(y_candidate)
        
        if len(samples_x) < n_samples:
            print(f"Warning: Only generated {len(samples_x)} samples out of {n_samples} requested")
        
        return (torch.tensor(samples_x, dtype=torch.float32), 
                torch.tensor(samples_y, dtype=torch.float32))
    
    def _estimate_gradient_norm(self, x: np.ndarray, bounds: List[Tuple[float, float]], 
                               eps: float = 1e-4) -> float:
        """Estimate gradient norm at a point using finite differences"""
        gradient = np.zeros_like(x)
        f_x = self.target_function(x)
        
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] = min(x_plus[i] + eps, bounds[i][1])  # Respect bounds
            
            x_minus = x.copy()
            x_minus[i] = max(x_minus[i] - eps, bounds[i][0])  # Respect bounds
            
            gradient[i] = (self.target_function(x_plus) - self.target_function(x_minus)) / (2 * eps)
        
        return np.linalg.norm(gradient)
    
    def sample_empc_focused(self, n_samples: int, bounds: List[Tuple[float, float]],
                           focus_near_optimum: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate samples focused on eMPC-relevant regions
        """
        # Add default control regions if none specified
        if not self.control_regions and not self.stability_regions:
            # Add region around origin (common control reference)
            center = np.zeros(self.dimensions)
            self.add_control_region(center, radius=2.0, weight=2.0)
            
            # Add stability region around operating point
            stability_bounds = [(-1.0, 1.0) for _ in range(self.dimensions)]
            self.add_stability_region(stability_bounds, weight=1.5)
        
        return self.sample_importance_weighted(n_samples, bounds, max_ae_threshold=0.1)

def generate_empc_training_data(function_name: str, n_train: int, n_val: int, 
                               bounds: List[Tuple[float, float]], 
                               dimensions: int = 2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate training and validation data optimized for eMPC applications
    """
    sampler = eMPCRejectionSampler(function_name, dimensions)
    
    # Generate training data with eMPC focus
    train_x, train_y = sampler.sample_empc_focused(n_train, bounds)
    
    # Generate validation data (can be more uniform)
    val_x, val_y = sampler.sample_empc_focused(n_val, bounds)
    
    return train_x, train_y, val_x, val_y

def evaluate_sampling_quality(x_samples: torch.Tensor, y_samples: torch.Tensor, 
                             function_name: str, bounds: List[Tuple[float, float]]) -> dict:
    """
    Evaluate the quality of generated samples for eMPC applications
    """
    x_np = x_samples.numpy()
    y_np = y_samples.numpy()
    
    # Basic statistics
    stats = {
        'n_samples': len(x_samples),
        'x_mean': np.mean(x_np, axis=0),
        'x_std': np.std(x_np, axis=0),
        'y_mean': np.mean(y_np),
        'y_std': np.std(y_np),
        'y_range': np.max(y_np) - np.min(y_np)
    }
    
    # Coverage analysis
    for i, (low, high) in enumerate(bounds):
        coverage = np.mean((x_np[:, i] >= low) & (x_np[:, i] <= high))
        stats[f'coverage_dim_{i}'] = coverage
    
    # Density analysis (simplified)
    # Count samples in central region (important for control)
    center_bounds = [((high + low) / 2 - (high - low) / 4, (high + low) / 2 + (high - low) / 4) 
                     for low, high in bounds]
    
    in_center = True
    for i, (low, high) in enumerate(center_bounds):
        in_center = in_center & (x_np[:, i] >= low) & (x_np[:, i] <= high)
    
    stats['center_density'] = np.mean(in_center)
    
    return stats