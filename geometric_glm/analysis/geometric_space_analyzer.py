import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import json

class GeometricSpaceAnalyzer:
    """Analyze the geometric properties of our trained GLM model."""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        
        # Extract geometric properties from model
        self.token_coordinates = model.geometric_tokenizer.token_coordinates.detach().cpu()
        self.connection_points = model.geometric_tokenizer.token_connection_points.detach().cpu()
        self.binding_energies = model.geometric_tokenizer.token_binding_energies.detach().cpu()
        self.semantic_layers = model.geometric_tokenizer.semantic_layers.detach().cpu()
        
        print(f"Analyzing geometric space for {len(self.tokenizer.word_to_id)} tokens")
        print(f"Geometric dimensions: {self.token_coordinates.shape[1]}")
        print(f"Connection points per token: {self.connection_points.shape[1]}")
    
    def analyze_token_clustering(self, sample_size: int = 100) -> Dict:
        """Analyze how tokens cluster in geometric space."""
        print("🔍 Analyzing token clustering in 128D geometric space...")
        
        # Get diverse token sample
        sample_tokens = self._get_diverse_token_sample(sample_size)
        
        # Get token IDs and coordinates
        token_ids = [self.tokenizer.word_to_id.get(token, 0) for token in sample_tokens]
        coords = self.token_coordinates[token_ids]
        
        # Perform PCA to reduce to 3D for visualization
        pca_3d = PCA(n_components=3)
        coords_3d = pca_3d.fit_transform(coords)
        
        # Perform t-SNE for 2D visualization
        tsne_2d = TSNE(n_components=2, random_state=42, perplexity=min(30, len(sample_tokens)-1))
        coords_2d = tsne_2d.fit_transform(coords)
        
        # Cluster analysis
        n_clusters = min(8, len(sample_tokens) // 5)
        if n_clusters > 1:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            clusters = kmeans.fit_predict(coords)
        else:
            clusters = np.zeros(len(sample_tokens))
        
        # Calculate pairwise distances
        distances = torch.cdist(coords, coords, p=2)
        
        results = {
            'tokens': sample_tokens,
            'coordinates_3d': coords_3d,
            'coordinates_2d': coords_2d,
            'clusters': clusters,
            'pca_explained_variance': pca_3d.explained_variance_ratio_,
            'distances': distances.numpy(),
            'geometric_stats': self._calculate_geometric_stats(coords)
        }
        
        return results
    
    def visualize_token_space(self, analysis_results: Dict, save_path: str = None):
        """Create visualizations of the token geometric space."""
        print("📊 Creating geometric space visualizations...")
        
        fig = plt.figure(figsize=(15, 12))
        
        # 3D PCA plot
        ax1 = fig.add_subplot(2, 2, 1, projection='3d')
        coords_3d = analysis_results['coordinates_3d']
        clusters = analysis_results['clusters']
        
        scatter = ax1.scatter(coords_3d[:, 0], coords_3d[:, 1], coords_3d[:, 2], 
                             c=clusters, cmap='viridis', alpha=0.7)
        ax1.set_title('3D PCA of Token Geometric Space')
        ax1.set_xlabel(f'PC1 ({analysis_results["pca_explained_variance"][0]:.1%})')
        ax1.set_ylabel(f'PC2 ({analysis_results["pca_explained_variance"][1]:.1%})')
        ax1.set_zlabel(f'PC3 ({analysis_results["pca_explained_variance"][2]:.1%})')
        
        # 2D t-SNE plot
        ax2 = fig.add_subplot(2, 2, 2)
        coords_2d = analysis_results['coordinates_2d']
        scatter2 = ax2.scatter(coords_2d[:, 0], coords_2d[:, 1], 
                              c=clusters, cmap='viridis', alpha=0.7)
        ax2.set_title('t-SNE of Token Geometric Space')
        ax2.set_xlabel('t-SNE 1')
        ax2.set_ylabel('t-SNE 2')
        
        # Distance heatmap
        ax3 = fig.add_subplot(2, 2, 3)
        distances = analysis_results['distances']
        sample_size = min(20, len(analysis_results['tokens']))
        im = ax3.imshow(distances[:sample_size, :sample_size], cmap='viridis')
        ax3.set_title('Pairwise Geometric Distances (Sample)')
        ax3.set_xticks(range(sample_size))
        ax3.set_yticks(range(sample_size))
        ax3.set_xticklabels(analysis_results['tokens'][:sample_size], rotation=45, ha='right')
        ax3.set_yticklabels(analysis_results['tokens'][:sample_size])
        plt.colorbar(im, ax=ax3)
        
        # Geometric statistics
        ax4 = fig.add_subplot(2, 2, 4)
        stats = analysis_results['geometric_stats']
        stat_names = list(stats.keys())
        stat_values = list(stats.values())
        
        ax4.bar(range(len(stat_names)), stat_values)
        ax4.set_title('Geometric Space Statistics')
        ax4.set_xticks(range(len(stat_names)))
        ax4.set_xticklabels(stat_names, rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📁 Saved visualization to {save_path}")
        
        plt.show()
        
        # Print cluster analysis
        self._print_cluster_analysis(analysis_results)
    
    def analyze_connection_patterns(self) -> Dict:
        """Analyze the 16 connection points per token."""
        print("🔗 Analyzing token connection patterns...")
        
        sample_tokens = self._get_diverse_token_sample(50)
        token_ids = [self.tokenizer.word_to_id.get(token, 0) for token in sample_tokens]
        
        # Extract connection points and energies
        connections = self.connection_points[token_ids]  # [n_tokens, 16, 128]
        energies = self.binding_energies[token_ids]      # [n_tokens, 16, 4]
        
        results = {
            'tokens': sample_tokens,
            'connection_patterns': self._analyze_connection_geometry(connections),
            'energy_patterns': self._analyze_binding_energies(energies),
            'connection_diversity': self._calculate_connection_diversity(connections)
        }
        
        return results
    
    def analyze_semantic_geometric_correlation(self) -> Dict:
        """Test if geometric distances correlate with semantic relationships."""
        print("🧠 Analyzing semantic-geometric correlation...")
        
        word_pairs = self._get_semantic_test_pairs()
        
        geometric_distances = []
        semantic_labels = []
        
        for word1, word2 in word_pairs:
            if word1 in self.tokenizer.word_to_id and word2 in self.tokenizer.word_to_id:
                id1 = self.tokenizer.word_to_id[word1]
                id2 = self.tokenizer.word_to_id[word2]
                
                # Geometric distance
                coord1 = self.token_coordinates[id1]
                coord2 = self.token_coordinates[id2]
                geo_dist = torch.norm(coord1 - coord2).item()
                
                geometric_distances.append(geo_dist)
                semantic_labels.append(self._get_semantic_relationship(word1, word2))
        
        results = {
            'word_pairs': word_pairs[:len(geometric_distances)],
            'geometric_distances': geometric_distances,
            'semantic_labels': semantic_labels,
            'correlation_analysis': self._calculate_semantic_correlation(
                geometric_distances, semantic_labels
            )
        }
        
        return results
    
    def _get_diverse_token_sample(self, n_tokens: int = 100) -> List[str]:
        """Get a diverse sample of tokens for analysis."""
        vocab = list(self.tokenizer.word_to_id.keys())
        
        # Categories of tokens to sample
        categories = {
            'common_words': ['the', 'and', 'is', 'in', 'to', 'of', 'a', 'that'],
            'mathematical': ['equation', 'function', 'integral', 'derivative', 'proof'],
            'logical': ['therefore', 'because', 'if', 'then', 'implies'],
            'abstract': ['concept', 'theory', 'principle', 'idea', 'philosophy'],
            'concrete': ['book', 'table', 'house', 'car', 'tree'],
            'emotions': ['happy', 'sad', 'angry', 'fear', 'love'],
            'actions': ['run', 'jump', 'think', 'calculate', 'understand']
        }
        
        sample = []
        for category, words in categories.items():
            for word in words:
                if word in vocab and len(sample) < n_tokens:
                    sample.append(word)
        
        # Fill remaining with random vocabulary
        remaining = n_tokens - len(sample)
        if remaining > 0:
            random_vocab = [w for w in vocab if w not in sample and w.isalpha() and len(w) > 2]
            sample.extend(random_vocab[:remaining])
        
        return sample[:n_tokens]
    
    def _calculate_geometric_stats(self, coords: torch.Tensor) -> Dict:
        """Calculate basic statistics of geometric coordinates."""
        return {
            'mean_dist_origin': torch.norm(coords, dim=1).mean().item(),
            'std_dist_origin': torch.norm(coords, dim=1).std().item(),
            'coord_variance': coords.var(dim=0).mean().item(),
            'pairwise_mean': torch.cdist(coords, coords).mean().item(),
            'pairwise_std': torch.cdist(coords, coords).std().item()
        }
    
    def _analyze_connection_geometry(self, connections: torch.Tensor) -> Dict:
        """Analyze the geometric patterns in connection points."""
        # connections: [n_tokens, 16, 128]
        
        # Calculate distances between connection points within each token
        intra_distances = []
        for i in range(connections.shape[0]):
            conn = connections[i]  # [16, 128]
            distances = torch.cdist(conn, conn)
            intra_distances.append(distances.mean().item())
        
        # Calculate connection point variance
        connection_variance = connections.var(dim=-1).mean(dim=-1)  # [n_tokens]
        
        return {
            'mean_intra_distance': np.mean(intra_distances),
            'std_intra_distance': np.std(intra_distances),
            'mean_variance': connection_variance.mean().item(),
            'connection_spread': connections.std(dim=1).mean().item()
        }
    
    def _analyze_binding_energies(self, energies: torch.Tensor) -> Dict:
        """Analyze the binding energy patterns."""
        # energies: [n_tokens, 16, 4] - 4 types of binding
        
        return {
            'mean_energies': energies.mean(dim=(0,1)).tolist(),
            'energy_variance': energies.var(dim=(0,1)).tolist(),
            'energy_range': (energies.min().item(), energies.max().item())
        }
    
    def _calculate_connection_diversity(self, connections: torch.Tensor) -> Dict:
        """Calculate how diverse the connection points are."""
        diversity_scores = []
        
        for i in range(connections.shape[0]):
            conn = connections[i]  # [16, 128]
            distances = torch.cdist(conn, conn)
            diversity = distances.mean().item()
            diversity_scores.append(diversity)
        
        return {
            'mean_diversity': np.mean(diversity_scores),
            'std_diversity': np.std(diversity_scores),
            'diversity_scores': diversity_scores
        }
    
    def _get_semantic_test_pairs(self) -> List[Tuple[str, str]]:
        """Get word pairs for semantic-geometric correlation testing."""
        return [
            # Synonyms (should be close)
            ('big', 'large'), ('small', 'tiny'), ('happy', 'joyful'),
            # Antonyms (should be far?)
            ('big', 'small'), ('happy', 'sad'), ('hot', 'cold'),
            # Related concepts
            ('dog', 'animal'), ('car', 'vehicle'), ('book', 'read'),
            # Mathematical
            ('equation', 'function'), ('integral', 'derivative'),
            # Logical
            ('if', 'then'), ('because', 'therefore'),
            # Unrelated
            ('car', 'philosophy'), ('tree', 'mathematics'), ('dog', 'equation')
        ]
    
    def _get_semantic_relationship(self, word1: str, word2: str) -> str:
        """Classify the semantic relationship between two words."""
        synonyms = [('big', 'large'), ('small', 'tiny'), ('happy', 'joyful')]
        antonyms = [('big', 'small'), ('happy', 'sad'), ('hot', 'cold')]
        related = [('dog', 'animal'), ('car', 'vehicle'), ('book', 'read')]
        
        pair = (word1, word2)
        reverse_pair = (word2, word1)
        
        if pair in synonyms or reverse_pair in synonyms:
            return 'synonym'
        elif pair in antonyms or reverse_pair in antonyms:
            return 'antonym'
        elif pair in related or reverse_pair in related:
            return 'related'
        else:
            return 'unrelated'
    
    def _calculate_semantic_correlation(self, distances: List[float], labels: List[str]) -> Dict:
        """Calculate correlation between geometric distance and semantic relationship."""
        label_to_numeric = {'synonym': 1, 'related': 2, 'antonym': 3, 'unrelated': 4}
        numeric_labels = [label_to_numeric[label] for label in labels]
        
        correlation = np.corrcoef(distances, numeric_labels)[0, 1] if len(distances) > 1 else 0.0
        
        # Group by semantic relationship
        grouped = {}
        for dist, label in zip(distances, labels):
            if label not in grouped:
                grouped[label] = []
            grouped[label].append(dist)
        
        group_stats = {}
        for label, group_distances in grouped.items():
            group_stats[label] = {
                'mean_distance': np.mean(group_distances),
                'std_distance': np.std(group_distances),
                'count': len(group_distances)
            }
        
        return {
            'correlation_coefficient': correlation,
            'group_statistics': group_stats,
            'interpretation': self._interpret_correlation(correlation, group_stats)
        }
    
    def _interpret_correlation(self, correlation: float, group_stats: Dict) -> str:
        """Interpret the semantic-geometric correlation results."""
        if abs(correlation) < 0.1:
            return "No meaningful correlation between geometric distance and semantic relationship"
        elif correlation > 0.3:
            return "Positive correlation: semantically similar words are geometrically closer"
        elif correlation < -0.3:
            return "Negative correlation: semantically similar words are geometrically farther"
        else:
            return "Weak correlation detected, needs further investigation"
    
    def _print_cluster_analysis(self, results: Dict):
        """Print detailed cluster analysis."""
        tokens = results['tokens']
        clusters = results['clusters']
        
        print("\n🎯 Token Clustering Analysis:")
        cluster_groups = {}
        for token, cluster in zip(tokens, clusters):
            if cluster not in cluster_groups:
                cluster_groups[cluster] = []
            cluster_groups[cluster].append(token)
        
        for cluster_id, cluster_tokens in cluster_groups.items():
            print(f"\nCluster {cluster_id}: {cluster_tokens[:10]}{'...' if len(cluster_tokens) > 10 else ''}")
    
    def generate_analysis_report(self, save_path: str = "analysis_report.json"):
        """Generate a comprehensive analysis report."""
        print("📝 Generating comprehensive geometric analysis report...")
        
        # Run all analyses
        clustering_results = self.analyze_token_clustering()
        connection_results = self.analyze_connection_patterns()
        correlation_results = self.analyze_semantic_geometric_correlation()
        
        report = {
            'model_info': {
                'vocab_size': len(self.tokenizer.word_to_id),
                'geometric_dim': self.token_coordinates.shape[1],
                'connection_points': self.connection_points.shape[1]
            },
            'clustering_analysis': self._prepare_for_json(clustering_results),
            'connection_analysis': self._prepare_for_json(connection_results),
            'semantic_correlation': self._prepare_for_json(correlation_results),
            'summary': self._generate_summary(clustering_results, connection_results, correlation_results)
        }
        
        # Save report
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📁 Analysis report saved to {save_path}")
        return report
    
    def _prepare_for_json(self, obj):
        """Prepare object for JSON serialization by converting numpy arrays."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._prepare_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._prepare_for_json(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj
    
    def _generate_summary(self, clustering, connection, correlation) -> Dict:
        """Generate a summary of key findings."""
        return {
            'key_findings': [
                f"Tokens cluster into {len(set(clustering['clusters']))} distinct geometric groups",
                f"Average connection diversity: {connection['connection_diversity']['mean_diversity']:.3f}",
                f"Semantic-geometric correlation: {correlation['correlation_analysis']['correlation_coefficient']:.3f}",
                correlation['correlation_analysis']['interpretation']
            ],
            'geometric_space_health': self._assess_geometric_space_health(clustering, connection),
            'recommendations': self._generate_recommendations(clustering, connection, correlation)
        }
    
    def _assess_geometric_space_health(self, clustering, connection) -> str:
        """Assess if the geometric space shows healthy learning patterns."""
        cluster_count = len(set(clustering['clusters']))
        token_count = len(clustering['tokens'])
        
        if cluster_count == 1:
            return "Poor: All tokens clustered together"
        elif cluster_count == token_count:
            return "Poor: No meaningful clustering"
        elif 2 <= cluster_count <= token_count // 3:
            return "Good: Meaningful clustering detected"
        else:
            return "Moderate: Some clustering present"
    
    def _generate_recommendations(self, clustering, connection, correlation) -> List[str]:
        """Generate recommendations based on analysis."""
        recommendations = []
        
        # Check correlation
        corr_coef = correlation['correlation_analysis']['correlation_coefficient']
        if abs(corr_coef) < 0.1:
            recommendations.append("Consider adding semantic regularization to align geometric and semantic spaces")
        
        # Check clustering
        cluster_count = len(set(clustering['clusters']))
        if cluster_count < 3:
            recommendations.append("Geometric space may need higher dimensionality or better initialization")
        
        # Check connection diversity
        diversity = connection['connection_diversity']['mean_diversity']
        if diversity < 0.5:
            recommendations.append("Connection points may be too similar - consider diversification")
        
        return recommendations