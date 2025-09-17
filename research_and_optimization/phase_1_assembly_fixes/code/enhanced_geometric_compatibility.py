"""
Enhanced Geometric Compatibility Engine
Preserves core geometric innovation while fixing assembly collapse.

This component enhances the original geometric compatibility concept with:
1. Multi-scale compatibility (local + global + semantic)
2. Energy diversity enforcement to prevent single attractor collapse
3. Context-aware geometric selection
4. Backward compatibility with existing model weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional


class DiversityRegularizer(nn.Module):
    """Prevents energy system collapse by enforcing diversity"""
    
    def __init__(self, min_energy_variance: float = 0.3):
        super().__init__()
        self.min_energy_variance = min_energy_variance
        self.diversity_loss_weight = nn.Parameter(torch.tensor(0.1))
        
    def enforce_energy_diversity(self, energies: torch.Tensor) -> torch.Tensor:
        """
        Ensure binding energies maintain sufficient variance to prevent collapse
        
        Args:
            energies: [batch, connection_points, binding_types] energy tensor
        
        Returns:
            Diversified energy tensor
        """
        batch_size, conn_points, binding_types = energies.shape
        
        # Calculate current variance across binding types
        energy_variance = torch.var(energies, dim=-1, keepdim=True)  # [batch, conn_points, 1]
        
        # Identify low-variance connections (collapse indicators)
        low_variance_mask = energy_variance < self.min_energy_variance
        
        if torch.any(low_variance_mask):
            # Add controlled noise to low-variance energies
            noise_strength = (self.min_energy_variance - energy_variance) * 0.5
            noise = torch.randn_like(energies) * noise_strength
            
            # Apply noise only where variance is too low
            energies = energies + noise * low_variance_mask.float()
            
            # Ensure energies remain in valid range [0.2, 1.0]
            energies = torch.clamp(energies, 0.2, 1.0)
        
        return energies
    
    def calculate_diversity_loss(self, energies: torch.Tensor) -> torch.Tensor:
        """Calculate loss to encourage energy diversity during training"""
        energy_variance = torch.var(energies, dim=-1)  # [batch, conn_points]
        target_variance = torch.full_like(energy_variance, self.min_energy_variance)
        
        # Penalize low variance
        diversity_loss = F.mse_loss(energy_variance, target_variance)
        return diversity_loss * self.diversity_loss_weight


class SemanticCompatibilityCalculator(nn.Module):
    """Calculates semantic compatibility to enhance geometric decisions"""
    
    def __init__(self, geometric_dim: int = 128):
        super().__init__()
        self.geometric_dim = geometric_dim
        
        # Semantic similarity network
        self.semantic_network = nn.Sequential(
            nn.Linear(geometric_dim * 2, geometric_dim),
            nn.ReLU(),
            nn.Linear(geometric_dim, geometric_dim // 2),
            nn.ReLU(),
            nn.Linear(geometric_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Domain compatibility matrix (enhanced from original 8x8)
        self.domain_compatibility = nn.Parameter(
            torch.eye(8) + torch.randn(8, 8) * 0.1
        )
        
    def forward(self, coords_i: torch.Tensor, coords_j: torch.Tensor, 
               domains_i: torch.Tensor, domains_j: torch.Tensor) -> torch.Tensor:
        """
        Calculate semantic compatibility between two tokens
        
        Args:
            coords_i, coords_j: Token coordinates [batch, geometric_dim]
            domains_i, domains_j: Semantic domain vectors [batch, 8]
        
        Returns:
            Semantic compatibility scores [batch]
        """
        # Coordinate-based semantic similarity
        coord_features = torch.cat([coords_i, coords_j], dim=-1)
        coord_similarity = self.semantic_network(coord_features).squeeze(-1)
        
        # Domain-based compatibility
        domain_compat_matrix = F.softmax(self.domain_compatibility, dim=-1)
        domain_scores = torch.einsum('bi,ij,bj->b', domains_i, domain_compat_matrix, domains_j)
        
        # Combined semantic compatibility
        semantic_compat = 0.6 * coord_similarity + 0.4 * domain_scores
        
        return semantic_compat


class TemporalCoherenceCalculator(nn.Module):
    """Ensures geometric selections maintain sequence coherence"""
    
    def __init__(self, geometric_dim: int = 128):
        super().__init__()
        self.geometric_dim = geometric_dim
        
        # Temporal coherence network
        self.coherence_network = nn.Sequential(
            nn.Linear(geometric_dim * 3, geometric_dim),  # prev, current, candidate
            nn.ReLU(),
            nn.Linear(geometric_dim, geometric_dim // 2),
            nn.ReLU(),
            nn.Linear(geometric_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, prev_coords: torch.Tensor, current_coords: torch.Tensor, 
               candidate_coords: torch.Tensor) -> torch.Tensor:
        """
        Calculate temporal coherence for sequence flow
        
        Args:
            prev_coords: Previous token coordinates [batch, geometric_dim]
            current_coords: Current context coordinates [batch, geometric_dim]  
            candidate_coords: Candidate next token coordinates [batch, geometric_dim]
        
        Returns:
            Temporal coherence scores [batch]
        """
        # Combine temporal context
        temporal_features = torch.cat([prev_coords, current_coords, candidate_coords], dim=-1)
        coherence_score = self.coherence_network(temporal_features).squeeze(-1)
        
        return coherence_score


class EnhancedGeometricCompatibilityEngine(nn.Module):
    """
    Enhanced version of the original geometric compatibility engine.
    Preserves core innovation while preventing assembly collapse.
    """
    
    def __init__(self, geometric_dim: int = 128, compatibility_scales: Dict = None):
        super().__init__()
        self.geometric_dim = geometric_dim
        
        # PRESERVE: Original geometric compatibility parameters (backward compatible)
        self.distance_scales = nn.Parameter(torch.tensor([1.0, 0.5, 2.0, 0.8]))
        self.energy_thresholds = nn.Parameter(torch.tensor([0.3, 0.5, 0.2, 0.4]))
        self.domain_compatibility = nn.Parameter(torch.eye(8) + torch.randn(8, 8) * 0.1)
        
        # ENHANCE: New components for preventing collapse
        self.diversity_regularizer = DiversityRegularizer()
        self.semantic_calculator = SemanticCompatibilityCalculator(geometric_dim)
        self.temporal_calculator = TemporalCoherenceCalculator(geometric_dim)
        
        # NEW: Multi-scale compatibility weights
        default_scales = {'geometric': 0.4, 'semantic': 0.35, 'temporal': 0.25}
        self.compatibility_scales = compatibility_scales or default_scales
        self.scale_weights = nn.Parameter(torch.tensor(list(self.compatibility_scales.values())))
        
        # NEW: Anti-collapse mechanism
        self.min_compatibility_gap = 0.1  # Prevent 98% gaps that cause single attractor
        self.max_winner_dominance = 0.7   # Prevent single token from dominating
        
    def calculate_original_geometric_compatibility(self, token_i: torch.Tensor, token_j: torch.Tensor, 
                                                  conn_i: torch.Tensor, conn_j: torch.Tensor,
                                                  energies_i: torch.Tensor, energies_j: torch.Tensor,
                                                  domains_i: torch.Tensor, domains_j: torch.Tensor) -> torch.Tensor:
        """
        PRESERVED: Original geometric compatibility calculation with memory optimization
        This maintains backward compatibility with existing model weights.
        """
        batch_size = token_i.shape[0]
        
        # Limit connection points for memory efficiency (preserve A100 optimization)
        max_connections = min(8, conn_i.shape[1])
        conn_i_limited = conn_i[:, :max_connections]
        conn_j_limited = conn_j[:, :max_connections]
        energies_i_limited = energies_i[:, :max_connections]
        energies_j_limited = energies_j[:, :max_connections]
        
        # PRESERVE: Original geometric distance calculation
        distances = torch.norm(conn_i_limited.unsqueeze(-2) - conn_j_limited.unsqueeze(-3), dim=-1)
        
        # PRESERVE: Original binding energy logic (use primary binding type)
        binding_type = 0  # A100 optimization - use primary type
        scaled_distances = distances * self.distance_scales[binding_type]
        
        # PRESERVE: Original energy masking
        energy_mask_i = energies_i_limited[:, :, binding_type] > self.energy_thresholds[binding_type]
        energy_mask_j = energies_j_limited[:, :, binding_type] > self.energy_thresholds[binding_type]
        combined_mask = energy_mask_i.unsqueeze(-1) & energy_mask_j.unsqueeze(-2)
        
        # PRESERVE: Original compatibility calculation
        base_compatibility = torch.exp(-scaled_distances) * combined_mask.float()
        geometric_compat = base_compatibility.mean()
        
        return geometric_compat
    
    def calculate_enhanced_compatibility(self, token_i: torch.Tensor, token_j: torch.Tensor,
                                       conn_i: torch.Tensor, conn_j: torch.Tensor,
                                       energies_i: torch.Tensor, energies_j: torch.Tensor,
                                       domains_i: torch.Tensor, domains_j: torch.Tensor,
                                       temporal_context: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        ENHANCED: Multi-scale compatibility calculation that preserves geometric innovation
        while preventing collapse through diversity and context awareness.
        """
        
        # ENHANCE: Apply energy diversity enforcement during training
        if self.training:
            energies_i = self.diversity_regularizer.enforce_energy_diversity(energies_i)
            energies_j = self.diversity_regularizer.enforce_energy_diversity(energies_j)
        
        # PRESERVE: Calculate original geometric compatibility
        geometric_compat = self.calculate_original_geometric_compatibility(
            token_i, token_j, conn_i, conn_j, energies_i, energies_j, domains_i, domains_j
        )
        
        # ENHANCE: Add semantic compatibility
        semantic_compat = self.semantic_calculator(token_i, token_j, domains_i, domains_j)
        
        # ENHANCE: Add temporal coherence if context available
        temporal_compat = torch.ones_like(semantic_compat)  # Default to neutral
        if temporal_context and 'prev_coords' in temporal_context:
            temporal_compat = self.temporal_calculator(
                temporal_context['prev_coords'], token_i, token_j
            )
        
        # ENHANCE: Weighted combination with learned scale parameters
        scales = F.softmax(self.scale_weights, dim=0)
        combined_compat = (
            scales[0] * geometric_compat +
            scales[1] * semantic_compat + 
            scales[2] * temporal_compat
        )
        
        # NEW: Anti-collapse mechanism - prevent single attractor dominance
        combined_compat = self.apply_anti_collapse_mechanism(combined_compat)
        
        # Return compatibility and diagnostic info
        compatibility_info = {
            'geometric': geometric_compat.item() if geometric_compat.numel() == 1 else geometric_compat.mean().item(),
            'semantic': semantic_compat.mean().item(),
            'temporal': temporal_compat.mean().item(),
            'combined': combined_compat.item() if combined_compat.numel() == 1 else combined_compat.mean().item(),
            'scales': scales.detach().cpu().numpy()
        }
        
        return combined_compat, compatibility_info
    
    def apply_anti_collapse_mechanism(self, compatibility_scores: torch.Tensor) -> torch.Tensor:
        """
        Prevent single attractor collapse by ensuring healthy competition between candidates.
        This addresses the 98% compatibility gap issue that causes repetition.
        """
        if len(compatibility_scores.shape) > 0 and compatibility_scores.numel() > 1:
            # Calculate current competition gap
            max_score = torch.max(compatibility_scores)
            second_max = torch.topk(compatibility_scores.flatten(), 2)[0][1]
            current_gap = max_score - second_max
            
            # If gap is too large (approaching single attractor), compress scores
            if current_gap > (1.0 - self.min_compatibility_gap):
                # Apply soft compression to maintain competition
                compressed_scores = F.softmax(compatibility_scores / 0.5, dim=-1) * 0.8 + 0.1
                return compressed_scores
        
        return compatibility_scores
    
    def get_diversity_loss(self, energies_i: torch.Tensor, energies_j: torch.Tensor) -> torch.Tensor:
        """Calculate diversity loss for training to prevent energy collapse"""
        if not self.training:
            return torch.tensor(0.0, device=energies_i.device)
        
        loss_i = self.diversity_regularizer.calculate_diversity_loss(energies_i)
        loss_j = self.diversity_regularizer.calculate_diversity_loss(energies_j) 
        
        return (loss_i + loss_j) / 2
    
    def load_original_weights(self, original_engine_state_dict: Dict):
        """Load weights from original compatibility engine for backward compatibility"""
        # Load preserved parameters
        if 'distance_scales' in original_engine_state_dict:
            self.distance_scales.data.copy_(original_engine_state_dict['distance_scales'])
        if 'energy_thresholds' in original_engine_state_dict:
            self.energy_thresholds.data.copy_(original_engine_state_dict['energy_thresholds'])
        if 'domain_compatibility' in original_engine_state_dict:
            self.domain_compatibility.data.copy_(original_engine_state_dict['domain_compatibility'])
        
        print("✅ Successfully loaded original compatibility engine weights")
        print("🔧 Enhanced components initialized with improved diversity mechanisms")


# Utility function for easy integration with existing model
def create_enhanced_compatibility_engine(original_engine=None, geometric_dim: int = 128):
    """
    Factory function to create enhanced compatibility engine with optional weight transfer
    """
    enhanced_engine = EnhancedGeometricCompatibilityEngine(geometric_dim)
    
    if original_engine is not None:
        # Transfer weights from original engine
        enhanced_engine.load_original_weights(original_engine.state_dict())
    
    return enhanced_engine


if __name__ == "__main__":
    # Test the enhanced compatibility engine
    print("🧪 Testing Enhanced Geometric Compatibility Engine")
    
    # Create test tensors
    batch_size = 2
    geometric_dim = 128
    connection_points = 16
    
    token_i = torch.randn(batch_size, geometric_dim)
    token_j = torch.randn(batch_size, geometric_dim)
    conn_i = torch.randn(batch_size, connection_points, geometric_dim)
    conn_j = torch.randn(batch_size, connection_points, geometric_dim)
    energies_i = torch.rand(batch_size, connection_points, 4) * 0.8 + 0.2
    energies_j = torch.rand(batch_size, connection_points, 4) * 0.8 + 0.2
    domains_i = torch.randn(batch_size, 8)
    domains_j = torch.randn(batch_size, 8)
    
    # Test enhanced engine
    engine = EnhancedGeometricCompatibilityEngine(geometric_dim)
    
    compatibility, info = engine.calculate_enhanced_compatibility(
        token_i, token_j, conn_i, conn_j, energies_i, energies_j, domains_i, domains_j
    )
    
    print(f"✅ Enhanced compatibility calculation successful!")
    print(f"   Geometric: {info['geometric']:.3f}")
    print(f"   Semantic: {info['semantic']:.3f}")
    print(f"   Temporal: {info['temporal']:.3f}")
    print(f"   Combined: {info['combined']:.3f}")
    print(f"   Scale weights: {info['scales']}")
    
    # Test diversity loss
    diversity_loss = engine.get_diversity_loss(energies_i, energies_j)
    print(f"   Diversity loss: {diversity_loss.item():.6f}")
    
    print("🎯 Enhanced Geometric Compatibility Engine ready for integration!")