"""
eMPC (extended Model Predictive Control) implementation
Simplified version for integration with GPR hyperparameter optimization
"""

import numpy as np
import torch
from .predict import predict_latent_mean_std
from .metrics import max_absolute_error, mean_absolute_error

class eMPCController:
    """
    Simplified eMPC controller that uses GPR predictions for control decisions
    """
    
    def __init__(self, prediction_horizon=10, control_horizon=3):
        self.prediction_horizon = prediction_horizon
        self.control_horizon = control_horizon
        self.control_constraints = {'u_min': -5.0, 'u_max': 5.0}
        self.state_constraints = {'x_min': -10.0, 'x_max': 10.0}
    
    def predict_states(self, model, initial_state, control_sequence):
        """
        Predict future states using the GPR model
        """
        states = [initial_state]
        current_state = initial_state
        
        for i, u in enumerate(control_sequence):
            # Create input for GPR (state + control)
            gpr_input = torch.tensor([[current_state, u]], dtype=torch.float32)
            
            # Predict next state using GPR
            mu, sigma = predict_latent_mean_std(model, gpr_input)
            next_state = mu[0]  # Take mean prediction
            
            states.append(next_state)
            current_state = next_state
        
        return np.array(states)
    
    def cost_function(self, states, controls, reference=0.0):
        """
        Quadratic cost function for MPC
        """
        Q = 1.0  # State penalty weight
        R = 0.1  # Control penalty weight
        
        state_cost = Q * np.sum((states - reference) ** 2)
        control_cost = R * np.sum(controls ** 2)
        
        return state_cost + control_cost
    
    def solve_mpc(self, model, current_state, reference_trajectory=None):
        """
        Solve MPC optimization problem using GPR model for predictions
        """
        if reference_trajectory is None:
            reference_trajectory = np.zeros(self.prediction_horizon)
        
        # Simple grid search for control optimization (can be replaced with more sophisticated methods)
        best_cost = np.inf
        best_controls = None
        
        # Generate candidate control sequences
        n_candidates = 50
        for _ in range(n_candidates):
            # Random control sequence within constraints
            controls = np.random.uniform(
                self.control_constraints['u_min'],
                self.control_constraints['u_max'],
                self.control_horizon
            )
            
            # Extend control sequence for full prediction horizon
            extended_controls = np.tile(controls, (self.prediction_horizon // self.control_horizon + 1))[:self.prediction_horizon]
            
            # Predict states
            predicted_states = self.predict_states(model, current_state, extended_controls)
            
            # Check state constraints
            if (predicted_states >= self.state_constraints['x_min']).all() and \
               (predicted_states <= self.state_constraints['x_max']).all():
                
                # Calculate cost
                cost = self.cost_function(predicted_states[1:], extended_controls, reference_trajectory)
                
                if cost < best_cost:
                    best_cost = cost
                    best_controls = controls
        
        return best_controls[0] if best_controls is not None else 0.0  # Return first control action

def run_empc_simulation(model, initial_state=0.0, simulation_steps=100, reference=0.0):
    """
    Run eMPC simulation with the trained GPR model
    """
    controller = eMPCController()
    
    states = [initial_state]
    controls = []
    current_state = initial_state
    
    for step in range(simulation_steps):
        # Solve MPC
        optimal_control = controller.solve_mpc(model, current_state, reference)
        controls.append(optimal_control)
        
        # Apply control and get next state (simulate system dynamics)
        # For demo purposes, using simple dynamics: x_{k+1} = x_k + u_k + noise
        noise = np.random.normal(0, 0.01)  # Small process noise
        next_state = current_state + optimal_control + noise
        
        states.append(next_state)
        current_state = next_state
    
    return np.array(states), np.array(controls)

def evaluate_empc_performance(model, n_simulations=10):
    """
    Evaluate eMPC performance with multiple simulations
    """
    max_errors = []
    mean_errors = []
    
    for _ in range(n_simulations):
        # Random initial state
        initial_state = np.random.uniform(-2.0, 2.0)
        
        # Run simulation
        states, controls = run_empc_simulation(model, initial_state)
        
        # Calculate tracking error (assuming reference is 0)
        reference = np.zeros_like(states)
        max_ae = max_absolute_error(reference, states)
        mean_ae = mean_absolute_error(reference, states)
        
        max_errors.append(max_ae)
        mean_errors.append(mean_ae)
    
    return {
        'max_ae_mean': np.mean(max_errors),
        'max_ae_std': np.std(max_errors),
        'mean_ae_mean': np.mean(mean_errors),
        'mean_ae_std': np.std(mean_errors)
    }