"""
Multimodal Feature Extraction Module
Extracts features from text, images, metadata, and social network
Author: Sneha Vasudev
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.preprocessing import StandardScaler
import torch
import warnings

warnings.filterwarnings('ignore')

from config import MODALITIES


class TextFeatureExtractor:
    """Extract text embeddings using transformers"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or MODALITIES['text']['model']
        self.tokenizer = None
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._init_model()
    
    def _init_model(self):
        """Initialize transformer model"""
        try:
            from transformers import AutoTokenizer, AutoModel
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            print(f"✓ Loaded {self.model_name}")
        except Exception as e:
            print(f"⚠️ Error loading transformer model: {e}")
    
    def extract_embeddings(self, texts: list, batch_size: int = 32) -> np.ndarray:
        """
        Extract BERT embeddings from texts
        
        Returns:
            Embeddings array of shape (n_texts, embedding_dim)
        """
        
        embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize
                encoded = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=MODALITIES['text']['max_length'],
                    return_tensors='pt'
                ).to(self.device)
                
                # Get embeddings (CLS token)
                outputs = self.model(**encoded)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def extract_linguistic_features(self, texts: pd.Series) -> pd.DataFrame:
        """Extract linguistic features from text"""
        
        features = pd.DataFrame()
        
        # Basic text statistics
        features['text_length'] = texts.str.len()
        features['word_count'] = texts.str.split().str.len()
        features['unique_words'] = texts.apply(lambda x: len(set(x.split())))
        
        # Linguistic patterns
        features['url_count'] = texts.str.count(r'http\S+|www\S+')
        features['hashtag_count'] = texts.str.count(r'#\w+')
        features['mention_count'] = texts.str.count(r'@\w+')
        features['emoji_count'] = texts.apply(lambda x: len([c for c in x if ord(c) > 127]))
        
        # Sentiment indicators (simple)
        features['uppercase_ratio'] = texts.apply(
            lambda x: len([c for c in x if c.isupper()]) / max(len(x), 1)
        )
        features['punctuation_count'] = texts.apply(
            lambda x: len([c for c in x if c in '!?.,;:'])
        )
        
        return features


class ImageFeatureExtractor:
    """Extract image features using CNN"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or MODALITIES['image']['model']
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._init_model()
    
    def _init_model(self):
        """Initialize CNN model for image feature extraction"""
        try:
            import torchvision.models as models
            
            if self.model_name == 'resnet50':
                self.model = models.resnet50(pretrained=True)
                self.model = torch.nn.Sequential(*list(self.model.children())[:-1])
            elif self.model_name == 'vgg16':
                self.model = models.vgg16(pretrained=True)
                self.model = torch.nn.Sequential(*list(self.model.features.children())[:-1])
            
            self.model.to(self.device)
            self.model.eval()
            print(f"✓ Loaded {self.model_name}")
        except Exception as e:
            print(f"⚠️ Error loading image model: {e}")
    
    def extract_embeddings(self, image_tensors: torch.Tensor) -> np.ndarray:
        """Extract CNN embeddings from images"""
        
        embeddings = []
        
        with torch.no_grad():
            image_tensors = image_tensors.to(self.device)
            outputs = self.model(image_tensors)
            embeddings = outputs.cpu().numpy()
        
        return embeddings.reshape(embeddings.shape[0], -1)
    
    def extract_image_statistics(self, images: list) -> pd.DataFrame:
        """Extract statistical features from images"""
        
        features = []
        
        for img in images:
            if img is None:
                features.append({
                    'image_mean': 0,
                    'image_std': 0,
                    'image_entropy': 0,
                })
                continue
            
            img_array = np.array(img)
            
            # Convert to grayscale if needed
            if len(img_array.shape) == 3:
                img_array = np.mean(img_array, axis=2)
            
            features.append({
                'image_mean': img_array.mean(),
                'image_std': img_array.std(),
                'image_entropy': self._calculate_entropy(img_array),
            })
        
        return pd.DataFrame(features)
    
    @staticmethod
    def _calculate_entropy(image: np.ndarray) -> float:
        """Calculate image entropy"""
        hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
        hist = hist[hist > 0]
        probabilities = hist / hist.sum()
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        return entropy


class MetadataFeatureExtractor:
    """Extract and process metadata features"""
    
    @staticmethod
    def extract_features(df: pd.DataFrame) -> pd.DataFrame:
        """Extract metadata features from posts"""
        
        features = pd.DataFrame()
        
        # Engagement features
        features['engagement_likes'] = df.get('engagement_likes', 0).fillna(0)
        features['engagement_shares'] = df.get('engagement_shares', 0).fillna(0)
        features['engagement_comments'] = df.get('engagement_comments', 0).fillna(0)
        
        # Normalize engagement by follower count
        follower_count = df.get('follower_count', 1).fillna(1).astype(float)
        features['engagement_rate'] = (
            (features['engagement_likes'] + features['engagement_shares'] + 
             features['engagement_comments']) / (follower_count + 1)
        )
        
        # Account features
        features['follower_count_log'] = np.log1p(follower_count)
        features['account_age_log'] = np.log1p(df.get('account_age', 0).fillna(0))
        
        # Post features
        features['post_length'] = df.get('post_length', 0).fillna(0)
        features['url_count'] = df.get('url_count', 0).fillna(0)
        features['hashtag_count'] = df.get('hashtag_count', 0).fillna(0)
        features['mention_count'] = df.get('mention_count', 0).fillna(0)
        
        return features
    
    @staticmethod
    def normalize_features(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple:
        """Normalize metadata features"""
        
        scaler = StandardScaler()
        X_train_norm = scaler.fit_transform(X_train)
        X_test_norm = scaler.transform(X_test)
        
        return X_train_norm, X_test_norm, scaler


class NetworkFeatureExtractor:
    """Extract features from social network graph"""
    
    @staticmethod
    def create_adjacency_matrix(df: pd.DataFrame, max_nodes: int = 1000) -> np.ndarray:
        """
        Create adjacency matrix from social network connections
        
        Represents connections between users/posts
        """
        
        # Create user-post interaction matrix
        if 'author' in df.columns:
            unique_authors = df['author'].unique()[:max_nodes]
            n_nodes = len(unique_authors)
            
            # Simple adjacency: connection if same author engages with similar content
            adjacency = np.eye(n_nodes)
            
            return adjacency
        
        return None
    
    @staticmethod
    def extract_graph_features(adjacency_matrix: np.ndarray) -> Dict:
        """Extract features from graph structure"""
        
        if adjacency_matrix is None:
            return {}
        
        # Calculate basic graph metrics
        degree = adjacency_matrix.sum(axis=1)
        
        return {
            'avg_degree': degree.mean(),
            'max_degree': degree.max(),
            'min_degree': degree.min(),
            'density': np.sum(adjacency_matrix) / (adjacency_matrix.shape[0] ** 2),
        }


class MultimodalFeatureExtractor:
    """Combined multimodal feature extraction"""
    
    def __init__(self):
        self.text_extractor = TextFeatureExtractor()
        self.image_extractor = ImageFeatureExtractor()
        self.metadata_extractor = MetadataFeatureExtractor()
        self.network_extractor = NetworkFeatureExtractor()
    
    def extract_all_modalities(
        self,
        df: pd.DataFrame,
        texts: Optional[list] = None,
        images: Optional[list] = None
    ) -> Dict[str, np.ndarray]:
        """
        Extract features from all modalities
        
        Returns:
            Dictionary with features for each modality
        """
        
        features = {}
        
        print("\n[Multimodal Feature Extraction]")
        
        # Text embeddings
        if texts is not None:
            print("Extracting text embeddings...")
            features['text_embeddings'] = self.text_extractor.extract_embeddings(texts)
            print(f"  ✓ Text embeddings: {features['text_embeddings'].shape}")
        
        # Text linguistic features
        print("Extracting linguistic features...")
        features['linguistic'] = self.text_extractor.extract_linguistic_features(
            df['text']
        ).values
        print(f"  ✓ Linguistic features: {features['linguistic'].shape}")
        
        # Image embeddings
        if images is not None:
            print("Extracting image embeddings...")
            image_tensors = torch.stack([torch.tensor(img) for img in images])
            features['image_embeddings'] = self.image_extractor.extract_embeddings(
                image_tensors
            )
            print(f"  ✓ Image embeddings: {features['image_embeddings'].shape}")
        
        # Metadata features
        print("Extracting metadata features...")
        features['metadata'] = self.metadata_extractor.extract_features(df).values
        print(f"  ✓ Metadata features: {features['metadata'].shape}")
        
        # Network features
        if 'author' in df.columns:
            print("Extracting network features...")
            adjacency = self.network_extractor.create_adjacency_matrix(df)
            if adjacency is not None:
                features['network_features'] = adjacency
                print(f"  ✓ Network adjacency: {adjacency.shape}")
        
        print("\n✓ Feature extraction complete!")
        
        return features


if __name__ == "__main__":
    print("Multimodal Feature Extraction module imported successfully")
