"""
Conditional Flow Matching for Neural Network Weight Generation (CFM-WG)

This module implements conditional Flow Matching with optional OT pairing,
combining the efficiency of DeepWeightFlow with D2NWG's dataset conditioning.

Key Components:
- FiLMLayer: Feature-wise Linear Modulation for condition injection
- ConditionalWeightSpaceFlowModel: Flow model with condition support
- ConditionalFlowMatching: Training framework for conditional generation
- OTConditionalFlowMatching: Extension with Optimal Transport pairing

Authors: [Your Name]
Date: 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FlowBatch:
    """Container for flow matching batch data"""
    t: torch.Tensor           # Time steps [B, 1]
    x0: torch.Tensor          # Source samples (noise) [B, D]
    xt: torch.Tensor          # Interpolated samples [B, D]
    x1: torch.Tensor          # Target samples (weights) [B, D]
    ut: torch.Tensor          # Target velocity (x1 - x0) [B, D]
    eps: torch.Tensor         # Noise for stochasticity [B, D]
    batch_size: int
    cond: Optional[torch.Tensor] = None  # Condition embedding [B, C]


class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM) Layer
    
    Applies affine transformation to features based on conditioning:
        output = gamma(cond) * input + beta(cond)
    
    This allows the condition to modulate the feature representations
    at each layer, enabling effective conditional generation.
    
    Reference: Perez et al., "FiLM: Visual Reasoning with a General 
    Conditioning Layer", AAAI 2018
    """
    def __init__(self, cond_dim: int, feat_dim: int):
        """
        Args:
            cond_dim: Dimension of condition embedding
            feat_dim: Dimension of features to modulate
        """
        super().__init__()
        self.gamma = nn.Linear(cond_dim, feat_dim)
        self.beta = nn.Linear(cond_dim, feat_dim)
        
        # Initialize gamma to 1 and beta to 0 for identity initialization
        nn.init.ones_(self.gamma.weight.data.mean(dim=1, keepdim=True))
        nn.init.zeros_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Apply FiLM modulation
        
        Args:
            x: Input features [B, feat_dim]
            cond: Condition embedding [B, cond_dim]
        
        Returns:
            Modulated features [B, feat_dim]
        """
        gamma = self.gamma(cond)
        beta = self.beta(cond)
        return gamma * x + beta


class ConditionalWeightSpaceFlowModel(nn.Module):
    """
    Conditional Flow Model for Weight Space Generation
    
    This model predicts the velocity field v(x_t, t, c) for the flow ODE:
        dx/dt = v(x_t, t, c)
    
    The architecture uses:
    - Time embedding via sinusoidal positional encoding + MLP
    - Condition embedding via MLP projection
    - FiLM layers for condition injection at multiple depths
    - Residual connections for stable training
    
    This is the core implementation for 方案1 (FiLM Condition Injection)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        cond_dim: int = 1024,
        num_layers: int = 4,
        dropout: float = 0.1,
        time_embed_dim: int = 64,
        use_residual: bool = True
    ):
        """
        Args:
            input_dim: Dimension of flattened weight vectors
            hidden_dim: Hidden layer dimension
            cond_dim: Dimension of condition embedding (from dataset encoder)
            num_layers: Number of hidden layers
            dropout: Dropout rate
            time_embed_dim: Dimension of time embedding
            use_residual: Whether to use residual connections
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.num_layers = num_layers
        self.use_residual = use_residual
        
        # Time embedding network
        # Uses sinusoidal encoding followed by MLP for rich time representation
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim * 2),
            nn.GELU(),
            nn.Linear(time_embed_dim * 2, time_embed_dim)
        )
        
        # Condition embedding network
        # Projects condition to hidden dimension for FiLM modulation
        self.cond_embed = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Input projection
        self.input_proj = nn.Linear(input_dim + time_embed_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        
        # Hidden layers with FiLM modulation
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.films = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        
        for i in range(num_layers):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.films.append(FiLMLayer(hidden_dim, hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, input_dim)
        
        # Zero initialization for output layer (important for stability)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
        
        logger.info(f"ConditionalWeightSpaceFlowModel initialized:")
        logger.info(f"  input_dim={input_dim}, hidden_dim={hidden_dim}")
        logger.info(f"  cond_dim={cond_dim}, num_layers={num_layers}")
        logger.info(f"  Total parameters: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Predict velocity field at (x, t) with optional conditioning
        
        Args:
            x: Current position in weight space [B, input_dim]
            t: Time step [B, 1] or [B]
            cond: Optional condition embedding [B, cond_dim]
        
        Returns:
            Predicted velocity [B, input_dim]
        """
        # Ensure t has correct shape
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        
        # Time embedding
        t_embed = self.time_embed(t)
        
        # Concatenate input with time embedding
        h = torch.cat([x, t_embed], dim=-1)
        
        # Input projection
        h = self.input_proj(h)
        h = self.input_norm(h)
        h = F.gelu(h)
        
        # Condition embedding (if provided)
        if cond is not None:
            c_embed = self.cond_embed(cond)
        else:
            c_embed = None
        
        # Hidden layers with FiLM modulation
        for i in range(self.num_layers):
            h_in = h  # Save for residual
            
            h = self.layers[i](h)
            h = self.norms[i](h)
            
            # Apply FiLM modulation if condition is available
            if c_embed is not None:
                h = self.films[i](h, c_embed)
            
            h = F.gelu(h)
            h = self.dropouts[i](h)
            
            # Residual connection
            if self.use_residual:
                h = h + h_in
        
        # Output projection
        velocity = self.output_proj(h)
        
        return velocity


class SinusoidalPositionEmbedding(nn.Module):
    """
    Sinusoidal position embedding for time encoding
    
    Provides a smooth, continuous representation of time that helps
    the model learn temporal dynamics of the flow.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Time values [B, 1]
        
        Returns:
            Sinusoidal embeddings [B, dim]
        """
        device = t.device
        half_dim = self.dim // 2
        
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t * embeddings.unsqueeze(0)
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        
        return embeddings


class ConditionalFlowMatching:
    """
    Conditional Flow Matching Training Framework
    
    Implements the conditional flow matching objective:
        L = E_{t, x0, x1, c} ||v_θ(x_t, t, c) - (x1 - x0)||^2
    
    where x_t = (1-t)x0 + t*x1 is the linear interpolation.
    
    This class handles:
    - Sampling from source (noise) and target (weights) distributions
    - Computing interpolated points and target velocities
    - Training loop with gradient accumulation support
    - Sampling via ODE integration (Euler or RK4)
    
    This is the core implementation for 方案1 (Conditional Generation)
    """
    
    def __init__(
        self,
        model: nn.Module,
        sourceloader: torch.utils.data.DataLoader,
        targetloader: torch.utils.data.DataLoader,
        cond_encoder: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
        sigma: float = 0.001,
        t_dist: str = "uniform"
    ):
        """
        Args:
            model: Flow model (ConditionalWeightSpaceFlowModel)
            sourceloader: DataLoader for source distribution (noise)
            targetloader: DataLoader for target distribution (weights)
            cond_encoder: Optional dataset condition encoder
            device: Computation device
            sigma: Noise level for stochasticity
            t_dist: Time distribution ("uniform" or "beta")
        """
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.sourceloader = sourceloader
        self.targetloader = targetloader
        self.cond_encoder = cond_encoder
        if self.cond_encoder is not None:
            self.cond_encoder = self.cond_encoder.to(self.device)
        
        self.sigma = sigma
        self.t_dist = t_dist
        
        self.best_loss = float('inf')
        self.best_model_state = None
        
        # Iterator management
        self._source_iter = None
        self._target_iter = None
    
    def _get_batch(self, loader, iterator_attr: str) -> torch.Tensor:
        """Get a batch from dataloader with iterator management"""
        iterator = getattr(self, iterator_attr)
        
        try:
            if iterator is None:
                iterator = iter(loader)
                setattr(self, iterator_attr, iterator)
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            setattr(self, iterator_attr, iterator)
            batch = next(iterator)
        
        # Handle different batch formats
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        
        return batch.to(self.device)
    
    def sample_time_and_flow(
        self,
        dataset_batch: Optional[torch.Tensor] = None
    ) -> FlowBatch:
        """
        Sample time, source, target, and compute interpolation
        
        Args:
            dataset_batch: Optional batch from target dataset for conditioning
        
        Returns:
            FlowBatch containing all necessary tensors for training
        """
        # Sample from source and target
        x0 = self._get_batch(self.sourceloader, '_source_iter')
        x1 = self._get_batch(self.targetloader, '_target_iter')
        
        # Align batch sizes
        batch_size = min(x0.size(0), x1.size(0))
        x0, x1 = x0[:batch_size], x1[:batch_size]
        
        # Sample time
        if self.t_dist == "beta":
            # Beta distribution biases towards t=0, helping early training
            t = torch.distributions.Beta(2.0, 5.0).sample((batch_size,)).to(self.device)
        else:
            t = torch.rand(batch_size, device=self.device)
        
        # Compute interpolation: x_t = (1-t)*x0 + t*x1
        t_expanded = t.view(-1, *([1] * (x0.dim() - 1)))
        mu_t = (1 - t_expanded) * x0 + t_expanded * x1
        
        # Add small noise for stochasticity
        epsilon = torch.randn_like(x0) * self.sigma
        xt = mu_t + epsilon
        
        # Target velocity: u_t = x1 - x0
        ut = x1 - x0
        
        # Encode condition if encoder is available
        cond = None
        if self.cond_encoder is not None and dataset_batch is not None:
            with torch.no_grad():
                cond = self.cond_encoder(dataset_batch.to(self.device))
        
        return FlowBatch(
            t=t.unsqueeze(-1),
            x0=x0,
            xt=xt,
            x1=x1,
            ut=ut,
            eps=epsilon,
            batch_size=batch_size,
            cond=cond
        )
    
    def compute_loss(self, flow: FlowBatch) -> torch.Tensor:
        """
        Compute flow matching loss
        
        Args:
            flow: FlowBatch from sample_time_and_flow
        
        Returns:
            MSE loss between predicted and target velocity
        """
        # Predict velocity
        v_pred = self.model(flow.xt, flow.t, flow.cond)
        
        # MSE loss against target velocity
        loss = F.mse_loss(v_pred, flow.ut)
        
        return loss
    
    def train(
        self,
        n_iters: int,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        dataset_loader: Optional[torch.utils.data.DataLoader] = None,
        log_freq: int = 100,
        accum_steps: int = 1,
        patience: int = 1000,
        checkpoint_freq: int = 1000,
        checkpoint_dir: str = "./checkpoints"
    ):
        """
        Train the flow model
        
        Args:
            n_iters: Number of training iterations
            optimizer: Optimizer for model parameters
            scheduler: Optional learning rate scheduler
            dataset_loader: Optional loader for conditioning data
            log_freq: Logging frequency
            accum_steps: Gradient accumulation steps
            patience: Early stopping patience
            checkpoint_freq: Checkpoint saving frequency
            checkpoint_dir: Directory for checkpoints
        """
        self.model.train()
        if self.cond_encoder is not None:
            self.cond_encoder.train()
        
        pbar = tqdm(range(n_iters), desc="Training")
        
        accumulated_loss = 0.0
        patience_counter = 0
        last_loss = float('inf')
        
        # Dataset iterator for conditioning
        dataset_iter = None
        if dataset_loader is not None:
            dataset_iter = iter(dataset_loader)
        
        for i in pbar:
            # Get conditioning batch if available
            dataset_batch = None
            if dataset_iter is not None:
                try:
                    dataset_batch = next(dataset_iter)
                    if isinstance(dataset_batch, (list, tuple)):
                        dataset_batch = dataset_batch[0]
                except StopIteration:
                    dataset_iter = iter(dataset_loader)
                    dataset_batch = next(dataset_iter)
                    if isinstance(dataset_batch, (list, tuple)):
                        dataset_batch = dataset_batch[0]
            
            # Sample and compute loss
            flow = self.sample_time_and_flow(dataset_batch)
            loss = self.compute_loss(flow)
            
            # Check for invalid loss
            if torch.isnan(loss) or torch.isinf(loss):
                logger.warning(f"Invalid loss at iteration {i}, skipping")
                continue
            
            # Gradient accumulation
            loss_scaled = loss / accum_steps
            loss_scaled.backward()
            accumulated_loss += loss.item()
            
            # Update weights
            if (i + 1) % accum_steps == 0:
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                if self.cond_encoder is not None:
                    torch.nn.utils.clip_grad_norm_(self.cond_encoder.parameters(), max_norm=1.0)
                
                optimizer.step()
                optimizer.zero_grad()
                
                if scheduler is not None:
                    scheduler.step()
                
                avg_loss = accumulated_loss / accum_steps
                
                # Track best model
                if avg_loss < self.best_loss:
                    self.best_loss = avg_loss
                    self.best_model_state = {
                        k: v.clone() for k, v in self.model.state_dict().items()
                    }
                
                # Early stopping check
                if avg_loss > last_loss:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Early stopping at iteration {i}")
                        break
                else:
                    patience_counter = 0
                
                last_loss = avg_loss
                accumulated_loss = 0.0
            
            # Logging
            if i % log_freq == 0:
                lr = optimizer.param_groups[0]['lr']
                pbar.set_description(f"Loss: {loss.item():.6f}, LR: {lr:.2e}")
            
            # Checkpointing
            if (i + 1) % checkpoint_freq == 0:
                self.save_checkpoint(f"{checkpoint_dir}/checkpoint_{i+1}.pt")
        
        # Load best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"Loaded best model with loss {self.best_loss:.6f}")
    
    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        cond: Optional[torch.Tensor] = None,
        n_steps: int = 50,
        method: str = "euler",
        return_trajectory: bool = False
    ) -> torch.Tensor:
        """
        Generate samples via ODE integration
        
        Args:
            n_samples: Number of samples to generate
            cond: Optional condition embedding [n_samples, cond_dim]
            n_steps: Number of integration steps
            method: Integration method ("euler" or "rk4")
            return_trajectory: Whether to return full trajectory
        
        Returns:
            Generated weight vectors [n_samples, input_dim]
        """
        self.model.eval()
        
        # Sample from source distribution (standard normal)
        x = torch.randn(n_samples, self.model.input_dim, device=self.device)
        
        # Time grid
        times = torch.linspace(0, 1, n_steps + 1, device=self.device)
        dt = times[1] - times[0]
        
        trajectory = [x.clone()] if return_trajectory else None
        
        for i, t in enumerate(times[:-1]):
            t_batch = torch.ones(n_samples, 1, device=self.device) * t
            
            if method == "euler":
                # Euler method: x_{t+dt} = x_t + v(x_t, t) * dt
                v = self.model(x, t_batch, cond)
                x = x + v * dt
            
            elif method == "rk4":
                # 4th order Runge-Kutta
                k1 = self.model(x, t_batch, cond)
                k2 = self.model(x + 0.5 * dt * k1, t_batch + 0.5 * dt, cond)
                k3 = self.model(x + 0.5 * dt * k2, t_batch + 0.5 * dt, cond)
                k4 = self.model(x + dt * k3, t_batch + dt, cond)
                x = x + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            
            if return_trajectory:
                trajectory.append(x.clone())
        
        self.model.train()
        
        if return_trajectory:
            return torch.stack(trajectory, dim=0)
        return x
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'best_loss': self.best_loss,
        }
        if self.cond_encoder is not None:
            checkpoint['cond_encoder_state_dict'] = self.cond_encoder.state_dict()
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        
        if self.cond_encoder is not None and 'cond_encoder_state_dict' in checkpoint:
            self.cond_encoder.load_state_dict(checkpoint['cond_encoder_state_dict'])
        
        logger.info(f"Checkpoint loaded from {path}")


class OTConditionalFlowMatching(ConditionalFlowMatching):
    """
    Optimal Transport Conditional Flow Matching
    
    Extends ConditionalFlowMatching with minibatch Optimal Transport pairing.
    Instead of random pairing between source and target samples, OT finds
    the optimal assignment that minimizes transport cost.
    
    Benefits:
    - Reduces path crossing during flow
    - Leads to straighter trajectories
    - Allows fewer integration steps for same quality
    - More stable training
    
    This is the core implementation for 方案2 (OT-CFM Enhancement)
    
    Reference: Tong et al., "Improving and Generalizing Flow-Based 
    Generative Models with Minibatch Optimal Transport", 2023
    """
    
    def __init__(
        self,
        *args,
        use_ot: bool = True,
        ot_reg: float = 0.0,
        **kwargs
    ):
        """
        Args:
            use_ot: Whether to use OT pairing
            ot_reg: Entropy regularization for Sinkhorn (0 = exact OT)
            *args, **kwargs: Passed to ConditionalFlowMatching
        """
        super().__init__(*args, **kwargs)
        self.use_ot = use_ot
        self.ot_reg = ot_reg
    
    def ot_pairing(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find optimal transport pairing between source and target
        
        Uses Hungarian algorithm (linear sum assignment) to find
        the permutation of x1 that minimizes total L2 distance to x0.
        
        Args:
            x0: Source samples [B, D]
            x1: Target samples [B, D]
        
        Returns:
            Tuple of (x0, permuted x1) with optimal pairing
        """
        with torch.no_grad():
            # Compute pairwise L2 distance matrix
            cost_matrix = torch.cdist(x0, x1, p=2)
            
            # Solve linear assignment problem (Hungarian algorithm)
            # This finds the assignment that minimizes total cost
            row_ind, col_ind = linear_sum_assignment(cost_matrix.cpu().numpy())
            
            # Permute x1 according to optimal assignment
            col_ind = torch.tensor(col_ind, device=x1.device, dtype=torch.long)
            x1_paired = x1[col_ind]
        
        return x0, x1_paired
    
    def sample_time_and_flow(
        self,
        dataset_batch: Optional[torch.Tensor] = None
    ) -> FlowBatch:
        """
        Sample with OT pairing
        
        Overrides parent method to apply OT pairing between
        source and target before computing interpolation.
        """
        # Sample from source and target
        x0 = self._get_batch(self.sourceloader, '_source_iter')
        x1 = self._get_batch(self.targetloader, '_target_iter')
        
        # Align batch sizes
        batch_size = min(x0.size(0), x1.size(0))
        x0, x1 = x0[:batch_size], x1[:batch_size]
        
        # Apply OT pairing
        if self.use_ot:
            x0, x1 = self.ot_pairing(x0, x1)
        
        # Sample time
        if self.t_dist == "beta":
            t = torch.distributions.Beta(2.0, 5.0).sample((batch_size,)).to(self.device)
        else:
            t = torch.rand(batch_size, device=self.device)
        
        # Compute interpolation
        t_expanded = t.view(-1, *([1] * (x0.dim() - 1)))
        mu_t = (1 - t_expanded) * x0 + t_expanded * x1
        
        # Add noise
        epsilon = torch.randn_like(x0) * self.sigma
        xt = mu_t + epsilon
        
        # Target velocity
        ut = x1 - x0
        
        # Encode condition
        cond = None
        if self.cond_encoder is not None and dataset_batch is not None:
            with torch.no_grad():
                cond = self.cond_encoder(dataset_batch.to(self.device))
        
        return FlowBatch(
            t=t.unsqueeze(-1),
            x0=x0,
            xt=xt,
            x1=x1,
            ut=ut,
            eps=epsilon,
            batch_size=batch_size,
            cond=cond
        )


# ============================================================================
# Utility Classes
# ============================================================================

class SimpleFlowModel(nn.Module):
    """
    Simple unconditional flow model (baseline)
    
    Useful for ablation studies comparing conditional vs unconditional.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        time_embed_dim: int = 64
    ):
        super().__init__()
        self.input_dim = input_dim
        
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.GELU()
        )
        
        self.net = nn.Sequential(
            nn.Linear(input_dim + time_embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            
            nn.Linear(hidden_dim, input_dim)
        )
        
        # Zero init output
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    
    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass (cond is ignored for compatibility)"""
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        t_embed = self.time_embed(t)
        combined = torch.cat([x, t_embed], dim=-1)
        return self.net(combined)


def create_flow_model(
    input_dim: int,
    hidden_dim: int = 512,
    cond_dim: Optional[int] = None,
    model_type: str = "conditional"
) -> nn.Module:
    """
    Factory function to create flow models
    
    Args:
        input_dim: Weight vector dimension
        hidden_dim: Hidden layer dimension
        cond_dim: Condition dimension (None for unconditional)
        model_type: "conditional" or "simple"
    
    Returns:
        Flow model instance
    """
    if model_type == "conditional" and cond_dim is not None:
        return ConditionalWeightSpaceFlowModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            cond_dim=cond_dim
        )
    else:
        return SimpleFlowModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim
        )
