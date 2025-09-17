"""
Phase 2: Attention System Recovery for Enhanced Geometric GLM

This module implements attention system recovery to activate all 8 attention heads
and integrate geometric features with the attention mechanism for improved performance.

Key objectives:
1. Activate all 8 attention heads (currently only 1/8 active)
2. Integrate geometric features with attention mechanism
3. Implement geometric head specialization
4. Recover spatial attention patterns
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import math


class GeometricAttentionHead(nn.Module):
    """
    Specialized attention head that incorporates geometric features
    for enhanced spatial reasoning in the attention mechanism.
    """
    
    def __init__(self, geometric_dim: int = 128, head_dim: int = 64, 
                 specialization: str = 'general'):
        super().__init__()
        self.geometric_dim = geometric_dim
        self.head_dim = head_dim
        self.specialization = specialization
        
        # Standard attention components
        self.query_proj = nn.Linear(geometric_dim, head_dim)
        self.key_proj = nn.Linear(geometric_dim, head_dim)
        self.value_proj = nn.Linear(geometric_dim, head_dim)
        
        # Geometric enhancement components
        self.geometric_query_proj = nn.Linear(geometric_dim, head_dim)
        self.geometric_key_proj = nn.Linear(geometric_dim, head_dim)
        self.spatial_bias = nn.Parameter(torch.zeros(head_dim, head_dim))
        
        # Specialization-specific components
        if specialization == 'spatial':
            self.spatial_attention = nn.MultiheadAttention(head_dim, 1, batch_first=True)
            self.spatial_norm = nn.LayerNorm(head_dim)
            self.spatial_proj = nn.Linear(geometric_dim, head_dim)  # Project coordinates to head_dim
        elif specialization == 'connection':
            self.connection_weights = nn.Parameter(torch.randn(16, head_dim))  # 16 connection points
            self.connection_norm = nn.LayerNorm(head_dim)
        elif specialization == 'energy':
            self.energy_projection = nn.Linear(1, head_dim)  # Project binding energy
            self.energy_gate = nn.Sigmoid()
        elif specialization == 'semantic':
            self.semantic_layers = nn.Parameter(torch.randn(8, head_dim))  # 8 semantic layers
            self.semantic_attention = nn.MultiheadAttention(head_dim, 1, batch_first=True)
        
        self.scale = 1.0 / math.sqrt(head_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, hidden_states: torch.Tensor, 
                coordinates: torch.Tensor,
                connection_points: torch.Tensor,
                binding_energies: torch.Tensor,
                semantic_layers: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Enhanced attention computation with geometric features
        """
        batch_size, seq_length, _ = hidden_states.shape
        
        # Standard attention computation
        queries = self.query_proj(hidden_states)
        keys = self.key_proj(hidden_states)
        values = self.value_proj(hidden_states)
        
        # Geometric enhancement
        geo_queries = self.geometric_query_proj(coordinates)
        geo_keys = self.geometric_key_proj(coordinates)
        
        # Combine standard and geometric attention
        enhanced_queries = queries + geo_queries
        enhanced_keys = keys + geo_keys
        
        # Apply specialization
        if self.specialization == 'spatial':
            enhanced_queries = self.apply_spatial_specialization(
                enhanced_queries, coordinates
            )
        elif self.specialization == 'connection':
            enhanced_queries = self.apply_connection_specialization(
                enhanced_queries, connection_points
            )
        elif self.specialization == 'energy':
            enhanced_queries = self.apply_energy_specialization(
                enhanced_queries, binding_energies
            )
        elif self.specialization == 'semantic':
            enhanced_queries = self.apply_semantic_specialization(
                enhanced_queries, semantic_layers
            )
        
        # Compute attention scores
        attention_scores = torch.matmul(enhanced_queries, enhanced_keys.transpose(-2, -1)) * self.scale
        
        # Add spatial bias based on geometric relationships
        spatial_bias = self.compute_spatial_bias(coordinates)
        attention_scores = attention_scores + spatial_bias
        
        # Apply attention mask if provided
        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(attention_mask == 0, -1e9)
        
        # Compute attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attended_values = torch.matmul(attention_weights, values)
        
        return attended_values, attention_weights
    
    def apply_spatial_specialization(self, queries: torch.Tensor, 
                                   coordinates: torch.Tensor) -> torch.Tensor:
        """Apply spatial reasoning specialization"""
        # Project coordinates to head dimension
        spatial_coords = self.spatial_proj(coordinates)
        
        # Enhanced spatial attention using projected coordinates
        spatial_features, _ = self.spatial_attention(
            spatial_coords, spatial_coords, spatial_coords
        )
        spatial_features = self.spatial_norm(spatial_features)
        return queries + 0.2 * spatial_features
    
    def apply_connection_specialization(self, queries: torch.Tensor,
                                      connection_points: torch.Tensor) -> torch.Tensor:
        """Apply connection point specialization"""
        batch_size, seq_length, num_connections, coord_dim = connection_points.shape
        
        # Average connection points for each token
        avg_connections = connection_points.mean(dim=2)  # [batch, seq, coord_dim]
        
        # Project to head dimension - ensure dimension compatibility
        if coord_dim > self.head_dim:
            # Use a subset of coordinates
            connection_features = avg_connections[:, :, :self.head_dim]
        else:
            # Pad if necessary
            padding = self.head_dim - coord_dim
            connection_features = F.pad(avg_connections, (0, padding))
        
        connection_features = self.connection_norm(connection_features)
        
        return queries + 0.3 * connection_features
    
    def apply_energy_specialization(self, queries: torch.Tensor,
                                  binding_energies: torch.Tensor) -> torch.Tensor:
        """Apply binding energy specialization"""
        # Project binding energies to head dimension
        energy_features = self.energy_projection(binding_energies.unsqueeze(-1))
        energy_gate = self.energy_gate(energy_features)
        
        return queries * (1 + 0.2 * energy_gate)
    
    def apply_semantic_specialization(self, queries: torch.Tensor,
                                    semantic_layers: torch.Tensor) -> torch.Tensor:
        """Apply semantic layer specialization"""
        batch_size, seq_length, num_layers = semantic_layers.shape
        
        # Create semantic layer embeddings
        layer_embeddings = self.semantic_layers.unsqueeze(0).expand(
            batch_size, -1, -1
        )  # [batch, 8, head_dim]
        
        # Apply semantic attention
        semantic_features, _ = self.semantic_attention(
            queries, layer_embeddings, layer_embeddings
        )
        
        return queries + 0.25 * semantic_features
    
    def compute_spatial_bias(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Compute spatial bias based on geometric distances"""
        batch_size, seq_length, coord_dim = coordinates.shape
        
        # Compute pairwise distances
        coord_expanded_1 = coordinates.unsqueeze(2)  # [batch, seq, 1, coord]
        coord_expanded_2 = coordinates.unsqueeze(1)  # [batch, 1, seq, coord]
        
        distances = torch.norm(coord_expanded_1 - coord_expanded_2, dim=-1)  # [batch, seq, seq]
        
        # Convert distances to attention bias (closer = higher attention)
        max_distance = distances.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        normalized_distances = distances / (max_distance + 1e-8)
        
        # Spatial bias: closer tokens get positive bias
        spatial_bias = -0.1 * normalized_distances
        
        return spatial_bias


class EnhancedGeometricAttention(nn.Module):
    """
    Enhanced multi-head attention system with geometric awareness
    and specialized attention heads for different aspects of geometric reasoning.
    """
    
    def __init__(self, geometric_dim: int = 128, num_heads: int = 8, head_dim: int = 64):
        super().__init__()
        self.geometric_dim = geometric_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        
        # Define head specializations
        specializations = [
            'spatial',      # Focus on spatial relationships
            'connection',   # Focus on connection points
            'energy',       # Focus on binding energies
            'semantic',     # Focus on semantic layers
            'general',      # General purpose
            'general',      # General purpose
            'general',      # General purpose
            'general'       # General purpose
        ]
        
        # Create specialized attention heads
        self.attention_heads = nn.ModuleList([
            GeometricAttentionHead(geometric_dim, head_dim, spec)
            for spec in specializations[:num_heads]
        ])
        
        # Output projection
        self.output_proj = nn.Linear(num_heads * head_dim, geometric_dim)
        self.output_norm = nn.LayerNorm(geometric_dim)
        self.dropout = nn.Dropout(0.1)
        
        # Head activation tracking
        self.head_activations = torch.zeros(num_heads)
        self.activation_threshold = 0.1
        
    def forward(self, hidden_states: torch.Tensor,
                coordinates: torch.Tensor,
                connection_points: torch.Tensor,
                binding_energies: torch.Tensor,
                semantic_layers: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                return_attention_weights: bool = False) -> Dict[str, torch.Tensor]:
        """
        Enhanced multi-head attention with geometric specialization
        """
        batch_size, seq_length, _ = hidden_states.shape
        
        # Collect outputs from all attention heads
        head_outputs = []
        head_attention_weights = []
        active_heads = 0
        
        for i, attention_head in enumerate(self.attention_heads):
            try:
                head_output, head_weights = attention_head(
                    hidden_states, coordinates, connection_points,
                    binding_energies, semantic_layers, attention_mask
                )
                
                head_outputs.append(head_output)
                head_attention_weights.append(head_weights)
                
                # Track head activation
                head_activation = head_weights.mean().item()
                self.head_activations[i] = head_activation
                
                if head_activation > self.activation_threshold:
                    active_heads += 1
                    
            except Exception as e:
                # Fallback for failed heads - ensure consistent shape
                print(f"⚠️ Attention head {i} ({attention_head.specialization}) failed: {e}")
                fallback_output = torch.zeros_like(hidden_states[:, :, :self.head_dim])  # Correct head_dim size
                head_outputs.append(fallback_output)
                head_attention_weights.append(torch.zeros(batch_size, seq_length, seq_length))
        
        # Ensure all head outputs have the same shape
        for i in range(len(head_outputs)):
            if head_outputs[i].shape[-1] != self.head_dim:
                # Resize to correct head dimension
                if head_outputs[i].shape[-1] > self.head_dim:
                    head_outputs[i] = head_outputs[i][:, :, :self.head_dim]
                else:
                    padding = self.head_dim - head_outputs[i].shape[-1]
                    head_outputs[i] = F.pad(head_outputs[i], (0, padding))
        
        # Concatenate head outputs
        concatenated_outputs = torch.cat(head_outputs, dim=-1)  # Should be [batch, seq, num_heads * head_dim]
        
        # Final projection
        attended_output = self.output_proj(concatenated_outputs)
        attended_output = self.output_norm(attended_output + hidden_states)  # Residual connection
        attended_output = self.dropout(attended_output)
        
        # Prepare output
        outputs = {
            'attended_output': attended_output,
            'active_heads': active_heads,
            'total_heads': self.num_heads,
            'head_activations': self.head_activations.clone(),
            'attention_recovery_success': active_heads >= 6  # Success if 6+ heads active
        }
        
        if return_attention_weights:
            outputs['attention_weights'] = head_attention_weights
        
        return outputs
    
    def get_attention_diagnostics(self) -> Dict[str, any]:
        """Get diagnostic information about attention system recovery"""
        active_heads = (self.head_activations > self.activation_threshold).sum().item()
        
        head_status = []
        for i, (head, activation) in enumerate(zip(self.attention_heads, self.head_activations)):
            head_status.append({
                'head_id': i,
                'specialization': head.specialization,
                'activation_level': activation.item(),
                'status': 'active' if activation > self.activation_threshold else 'inactive'
            })
        
        return {
            'total_heads': self.num_heads,
            'active_heads': active_heads,
            'activation_rate': active_heads / self.num_heads,
            'recovery_success': active_heads >= 6,
            'head_details': head_status,
            'avg_activation': self.head_activations.mean().item()
        }


class AttentionSystemRecovery:
    """
    System for recovering and enhancing the attention mechanism
    in the Enhanced Geometric GLM.
    """
    
    def __init__(self, original_attention_dim: int = 128):
        self.original_attention_dim = original_attention_dim
        self.recovery_stats = {
            'heads_recovered': 0,
            'recovery_attempts': 0,
            'success_rate': 0.0
        }
    
    def integrate_enhanced_attention(self, model, geometric_dim: int = 128) -> bool:
        """
        Integrate enhanced geometric attention into existing model
        """
        print("🔧 Integrating Enhanced Geometric Attention System...")
        
        try:
            # Replace the attention mechanism
            enhanced_attention = EnhancedGeometricAttention(
                geometric_dim=geometric_dim,
                num_heads=8,
                head_dim=64
            )
            
            # Transfer weights if possible
            if hasattr(model, 'geometric_attention'):
                self.transfer_attention_weights(model.geometric_attention, enhanced_attention)
            
            # Replace attention system
            model.enhanced_geometric_attention = enhanced_attention
            
            print("✅ Enhanced Geometric Attention integrated successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Attention integration failed: {e}")
            return False
    
    def transfer_attention_weights(self, original_attention, enhanced_attention):
        """Transfer weights from original to enhanced attention system"""
        print("📦 Transferring original attention weights...")
        
        try:
            # Transfer compatible weights
            original_state = original_attention.state_dict()
            enhanced_state = enhanced_attention.state_dict()
            
            transferred = 0
            for name, param in original_state.items():
                if name in enhanced_state and param.shape == enhanced_state[name].shape:
                    enhanced_state[name].copy_(param)
                    transferred += 1
            
            enhanced_attention.load_state_dict(enhanced_state)
            print(f"✅ Transferred {transferred} compatible weight tensors")
            
        except Exception as e:
            print(f"⚠️ Weight transfer partial: {e}")
    
    def test_attention_recovery(self, model, test_input: torch.Tensor,
                              coordinates: torch.Tensor,
                              connection_points: torch.Tensor,
                              binding_energies: torch.Tensor,
                              semantic_layers: torch.Tensor) -> Dict[str, any]:
        """Test the recovered attention system"""
        
        print("🧪 Testing Attention System Recovery...")
        
        if not hasattr(model, 'enhanced_geometric_attention'):
            return {'error': 'Enhanced attention not integrated'}
        
        model.eval()
        with torch.no_grad():
            # Test enhanced attention
            attention_outputs = model.enhanced_geometric_attention(
                test_input, coordinates, connection_points,
                binding_energies, semantic_layers,
                return_attention_weights=True
            )
            
            # Get diagnostics
            diagnostics = model.enhanced_geometric_attention.get_attention_diagnostics()
            
            # Update recovery stats
            self.recovery_stats['recovery_attempts'] += 1
            if diagnostics['recovery_success']:
                self.recovery_stats['heads_recovered'] = diagnostics['active_heads']
                self.recovery_stats['success_rate'] = self.recovery_stats['heads_recovered'] / 8
        
        print(f"🎯 Attention Recovery Results:")
        print(f"   Active Heads: {diagnostics['active_heads']}/8")
        print(f"   Activation Rate: {diagnostics['activation_rate']:.1%}")
        print(f"   Recovery Success: {'✅' if diagnostics['recovery_success'] else '❌'}")
        
        return {
            'attention_outputs': attention_outputs,
            'diagnostics': diagnostics,
            'recovery_stats': self.recovery_stats
        }


def create_attention_recovery_system() -> AttentionSystemRecovery:
    """Factory function to create attention recovery system"""
    return AttentionSystemRecovery()


if __name__ == "__main__":
    print("🔧 Attention System Recovery - Component Testing")
    print("=" * 50)
    
    # Test components
    geometric_dim = 128
    batch_size = 2
    seq_length = 10
    
    # Create test data
    hidden_states = torch.randn(batch_size, seq_length, geometric_dim)
    coordinates = torch.randn(batch_size, seq_length, geometric_dim)
    connection_points = torch.randn(batch_size, seq_length, 16, geometric_dim)
    binding_energies = torch.randn(batch_size, seq_length)
    semantic_layers = torch.randn(batch_size, seq_length, 8)
    
    # Test enhanced attention
    enhanced_attention = EnhancedGeometricAttention(geometric_dim)
    
    outputs = enhanced_attention(
        hidden_states, coordinates, connection_points,
        binding_energies, semantic_layers,
        return_attention_weights=True
    )
    
    print(f"✅ Enhanced Attention Test Results:")
    print(f"   Output shape: {outputs['attended_output'].shape}")
    print(f"   Active heads: {outputs['active_heads']}/8")
    print(f"   Recovery success: {outputs['attention_recovery_success']}")
    
    # Get diagnostics
    diagnostics = enhanced_attention.get_attention_diagnostics()
    print(f"\n📊 Attention Diagnostics:")
    for head_info in diagnostics['head_details']:
        status_emoji = "✅" if head_info['status'] == 'active' else "❌"
        print(f"   Head {head_info['head_id']} ({head_info['specialization']}): {status_emoji} {head_info['activation_level']:.3f}")
    
    print("\n🎯 Attention System Recovery components ready for integration!")