"""
Multimodal Neural Network Models
Text, Image, Metadata, and Network fusion for phishing detection
Author: Sneha Vasudev
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np

from config import NETWORK_CONFIG, MODALITIES


class TextEncoder(nn.Module):
    """Text encoder using pre-trained transformers"""
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(512, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Text embeddings (batch_size, 768)
        Returns:
            Encoded text features (batch_size, output_dim)
        """
        return self.encoder(x)


class ImageEncoder(nn.Module):
    """Image encoder using CNN features"""
    
    def __init__(self, input_dim: int = 2048, output_dim: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(512, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Image features (batch_size, 2048)
        Returns:
            Encoded image features (batch_size, output_dim)
        """
        return self.encoder(x)


class MetadataEncoder(nn.Module):
    """Metadata encoder for tabular features"""
    
    def __init__(self, input_dim: int = 15, output_dim: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(128, output_dim),
            nn.ReLU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Metadata features (batch_size, input_dim)
        Returns:
            Encoded metadata features (batch_size, output_dim)
        """
        return self.encoder(x)


class GraphAttentionLayer(nn.Module):
    """Graph Attention Network layer"""
    
    def __init__(self, in_dim: int, out_dim: int, num_heads: int = 8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        
        self.attention = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=num_heads,
            dropout=NETWORK_CONFIG['dropout_rate'],
            batch_first=True
        )
        self.fc = nn.Linear(in_dim, out_dim)
    
    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features (batch_size, num_nodes, in_dim)
            adjacency: Adjacency matrix (num_nodes, num_nodes)
        Returns:
            Updated node features (batch_size, num_nodes, out_dim)
        """
        attn_output, _ = self.attention(x, x, x)
        out = self.fc(attn_output)
        return out


class NetworkEncoder(nn.Module):
    """Network encoder using Graph Attention Networks"""
    
    def __init__(self, input_dim: int = 128, output_dim: int = 256, num_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        self.gat_layers = nn.ModuleList([
            GraphAttentionLayer(input_dim if i == 0 else output_dim, output_dim)
            for i in range(num_layers)
        ])
        
        self.pool = nn.AdaptiveAvgPool1d(1)
    
    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features (batch_size, num_nodes, input_dim)
            adjacency: Adjacency matrix (num_nodes, num_nodes)
        Returns:
            Graph representation (batch_size, output_dim)
        """
        for layer in self.gat_layers:
            x = layer(x, adjacency)
        
        # Global average pooling
        x = x.transpose(1, 2)  # (batch, output_dim, num_nodes)
        x = self.pool(x).squeeze(-1)  # (batch, output_dim)
        
        return x


class AttentionFusion(nn.Module):
    """Attention-based multimodal fusion"""
    
    def __init__(self, modality_dims: Dict[str, int], output_dim: int = 256):
        super().__init__()
        
        # Linear layers for each modality
        self.modality_layers = nn.ModuleDict({
            name: nn.Linear(dim, output_dim)
            for name, dim in modality_dims.items()
        })
        
        # Attention weights
        self.attention_weights = nn.ParameterDict({
            name: nn.Parameter(torch.ones(1, dtype=torch.float32))
            for name in modality_dims.keys()
        })
        
        # Normalization
        self.softmax = nn.Softmax(dim=0)
    
    def forward(self, modalities: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            modalities: Dictionary of modality features
        Returns:
            Fused representation
        """
        processed = {}
        weights = []
        
        for name, features in modalities.items():
            if name in self.modality_layers:
                processed[name] = self.modality_layers[name](features)
                weights.append(self.attention_weights[name])
        
        # Attention-weighted fusion
        weights = self.softmax(torch.stack(weights))
        
        fused = torch.zeros_like(list(processed.values())[0])
        for i, (name, features) in enumerate(processed.items()):
            fused += weights[i] * features
        
        return fused


class MultimodalPhishingDetector(nn.Module):
    """
    Multimodal neural network for social media phishing detection
    
    Combines text, image, metadata, and network features
    """
    
    def __init__(self):
        super().__init__()
        
        # Encoders for each modality
        self.text_encoder = TextEncoder(
            input_dim=MODALITIES['text']['embedding_dim'],
            output_dim=NETWORK_CONFIG['embedding_dim']
        )
        
        self.image_encoder = ImageEncoder(
            input_dim=MODALITIES['image']['embedding_dim'],
            output_dim=NETWORK_CONFIG['embedding_dim']
        )
        
        self.metadata_encoder = MetadataEncoder(
            input_dim=15,  # Number of metadata features
            output_dim=NETWORK_CONFIG['embedding_dim']
        )
        
        self.network_encoder = NetworkEncoder(
            input_dim=MODALITIES['network']['embedding_dim'],
            output_dim=NETWORK_CONFIG['embedding_dim'],
            num_layers=MODALITIES['network']['num_layers']
        )
        
        # Attention fusion
        self.fusion = AttentionFusion(
            modality_dims={
                'text': NETWORK_CONFIG['embedding_dim'],
                'image': NETWORK_CONFIG['embedding_dim'],
                'metadata': NETWORK_CONFIG['embedding_dim'],
                'network': NETWORK_CONFIG['embedding_dim'],
            },
            output_dim=NETWORK_CONFIG['embedding_dim']
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(NETWORK_CONFIG['embedding_dim'], NETWORK_CONFIG['hidden_dims'][0]),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(NETWORK_CONFIG['hidden_dims'][0], NETWORK_CONFIG['hidden_dims'][1]),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(NETWORK_CONFIG['hidden_dims'][1], NETWORK_CONFIG['hidden_dims'][2]),
            nn.ReLU(),
            nn.Dropout(NETWORK_CONFIG['dropout_rate']),
            nn.Linear(NETWORK_CONFIG['hidden_dims'][2], 2),  # Binary classification
        )
    
    def forward(
        self,
        text_embeddings: torch.Tensor,
        image_embeddings: Optional[torch.Tensor] = None,
        metadata_features: Optional[torch.Tensor] = None,
        network_features: Optional[torch.Tensor] = None,
        adjacency_matrix: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for multimodal phishing detection
        
        Args:
            text_embeddings: (batch_size, 768)
            image_embeddings: (batch_size, 2048)
            metadata_features: (batch_size, 15)
            network_features: (batch_size, num_nodes, 128)
            adjacency_matrix: (num_nodes, num_nodes)
        
        Returns:
            logits: Classification logits (batch_size, 2)
            features: Fused feature representation (batch_size, embedding_dim)
        """
        
        # Encode text
        text_features = self.text_encoder(text_embeddings)
        
        # Encode modalities
        modalities = {'text': text_features}
        
        if image_embeddings is not None:
            image_features = self.image_encoder(image_embeddings)
            modalities['image'] = image_features
        
        if metadata_features is not None:
            metadata_encoded = self.metadata_encoder(metadata_features)
            modalities['metadata'] = metadata_encoded
        
        if network_features is not None and adjacency_matrix is not None:
            network_encoded = self.network_encoder(network_features, adjacency_matrix)
            modalities['network'] = network_encoded
        
        # Fuse modalities
        fused = self.fusion(modalities)
        
        # Classify
        logits = self.classifier(fused)
        
        return logits, fused


class ExplainablePhishingDetector(MultimodalPhishingDetector):
    """
    Extended multimodal detector with explainability features
    Tracks intermediate representations for interpretation
    """
    
    def __init__(self):
        super().__init__()
        self.intermediate_features = {}
    
    def forward(
        self,
        text_embeddings: torch.Tensor,
        image_embeddings: Optional[torch.Tensor] = None,
        metadata_features: Optional[torch.Tensor] = None,
        network_features: Optional[torch.Tensor] = None,
        adjacency_matrix: Optional[torch.Tensor] = None,
        return_intermediate: bool = True
    ) -> Dict:
        """
        Forward pass with intermediate feature tracking
        
        Returns:
            Dictionary with logits and intermediate representations
        """
        
        # Text encoding
        text_features = self.text_encoder(text_embeddings)
        
        modalities = {'text': text_features}
        
        # Image encoding
        if image_embeddings is not None:
            image_features = self.image_encoder(image_embeddings)
            modalities['image'] = image_features
        
        # Metadata encoding
        if metadata_features is not None:
            metadata_encoded = self.metadata_encoder(metadata_features)
            modalities['metadata'] = metadata_encoded
        
        # Network encoding
        if network_features is not None and adjacency_matrix is not None:
            network_encoded = self.network_encoder(network_features, adjacency_matrix)
            modalities['network'] = network_encoded
        
        # Fusion
        fused = self.fusion(modalities)
        
        # Classification
        logits = self.classifier(fused)
        
        result = {
            'logits': logits,
            'probabilities': F.softmax(logits, dim=1),
            'fused_features': fused,
        }
        
        if return_intermediate:
            result['modality_features'] = modalities
        
        return result


if __name__ == "__main__":
    print("Neural network models imported successfully")
