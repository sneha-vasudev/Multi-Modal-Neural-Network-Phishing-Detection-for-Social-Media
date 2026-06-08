"""
Configuration Settings for Social Media Multimodal Neural System
Multi-Modal Phishing Detection in Social Media Platforms
Author: Sneha Vasudev
Date: 2026
"""

import os
from pathlib import Path

# Project structure
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"

# Create directories
for dir_path in [DATA_DIR, OUTPUT_DIR, MODEL_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ============= DATASET CONFIGURATION =============
DATASET_PATHS = {
    "social_media_phishing": DATA_DIR / "social_media_phishing.csv",
    "twitter_posts": DATA_DIR / "twitter_posts.csv",
    "facebook_posts": DATA_DIR / "facebook_posts.csv",
    "instagram_posts": DATA_DIR / "instagram_posts.csv",
    "whatsapp_messages": DATA_DIR / "whatsapp_messages.csv",
}

# ============= MODALITY CONFIGURATION =============
MODALITIES = {
    'text': {
        'model': 'bert-base-uncased',
        'max_length': 512,
        'embedding_dim': 768,
    },
    'image': {
        'model': 'resnet50',
        'image_size': 224,
        'embedding_dim': 2048,
    },
    'metadata': {
        'features': ['account_age', 'follower_count', 'engagement_rate', 
                    'post_frequency', 'content_diversity'],
        'embedding_dim': 64,
    },
    'network': {
        'embedding_dim': 128,
        'num_layers': 2,
        'gnn_type': 'GAT',  # Graph Attention Network
    }
}

# ============= NETWORK ARCHITECTURE =============
NETWORK_CONFIG = {
    'embedding_dim': 256,
    'hidden_dims': [512, 256, 128],
    'dropout_rate': 0.3,
    'num_heads': 8,  # For attention mechanism
    'fusion_method': 'concat',  # Options: 'concat', 'bilinear', 'attention'
}

# ============= TRAINING CONFIGURATION =============
TRAINING_CONFIG = {
    'batch_size': 32,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'early_stopping_patience': 10,
    'val_split': 0.2,
    'test_split': 0.1,
}

# ============= OPTIMIZATION =============
OPTIMIZER = {
    'type': 'adamw',  # AdamW, SGD, etc.
    'learning_rate': 1e-4,
    'betas': (0.9, 0.999),
    'weight_decay': 1e-5,
}

SCHEDULER = {
    'type': 'cosine',  # 'cosine', 'linear', 'exponential'
    'warmup_steps': 500,
    'total_steps': 10000,
}

# ============= LOSS FUNCTIONS =============
LOSS_WEIGHTS = {
    'phishing': 1.0,
    'adversarial': 0.5,
    'consistency': 0.3,
}

# ============= HUMAN-IN-THE-LOOP =============
HITL_CONFIG = {
    'enabled': True,
    'uncertainty_threshold': 0.5,
    'max_queries_per_epoch': 100,
    'retraining_frequency': 10,  # epochs
    'active_learning_strategy': 'uncertainty',  # 'uncertainty', 'entropy', 'margin'
}

# ============= EXPLAINABILITY =============
EXPLAINABILITY = {
    'enabled': True,
    'method': 'shap',  # SHAP, LIME, Attention
    'num_features_to_explain': 20,
    'background_samples': 100,
}

# ============= GRAPH CONFIGURATION =============
GRAPH_CONFIG = {
    'num_nodes': 5000,  # Social network nodes
    'gnn_type': 'GAT',  # Graph Attention Network
    'num_layers': 2,
    'num_heads': 8,
    'dropout': 0.3,
    'add_self_loops': True,
}

# ============= EMBEDDING DRIFT DETECTION =============
DRIFT_DETECTION = {
    'enabled': True,
    'method': 'ks_test',  # Kolmogorov-Smirnov test
    'monitoring_frequency': 100,  # batches
    'drift_threshold': 0.05,
}

# ============= DATA AUGMENTATION =============
AUGMENTATION = {
    'text_augmentation': True,
    'text_methods': ['paraphrase', 'synonym_replacement', 'random_insertion'],
    'image_augmentation': True,
    'image_transforms': ['rotation', 'flip', 'brightness', 'contrast'],
    'mixup_enabled': True,
    'mixup_alpha': 0.2,
}

# ============= EVALUATION METRICS =============
METRICS = {
    'primary': 'f1',
    'secondary': ['accuracy', 'precision', 'recall', 'auc_roc', 'auc_pr'],
    'per_platform': True,  # Evaluate per social media platform
    'per_modality': True,  # Evaluate per data modality
}

# ============= MODEL SAVING =============
CHECKPOINTING = {
    'enabled': True,
    'save_frequency': 5,  # epochs
    'keep_best_k': 3,
    'save_optimizer_state': True,
}

# ============= LOGGING & MONITORING =============
LOGGING = {
    'level': 'INFO',
    'tensorboard_enabled': True,
    'wandb_enabled': False,
    'log_frequency': 50,  # batches
}

# ============= INFERENCE =============
INFERENCE = {
    'batch_size': 64,
    'num_workers': 4,
    'return_confidence': True,
    'return_explanations': True,
    'device': 'cuda',  # 'cuda', 'cpu'
}

# ============= DEPLOYMENT =============
DEPLOYMENT = {
    'api_enabled': True,
    'api_port': 8000,
    'model_server': 'flask',  # 'flask', 'fastapi'
    'quantization': True,
    'quantization_bits': 8,
}

# ============= RANDOM SEED =============
RANDOM_SEED = 42

# ============= DATA LABELS =============
LABELS = {
    'phishing': 1,
    'legitimate': 0,
}

LABEL_NAMES = {
    0: 'legitimate',
    1: 'phishing',
}

# ============= PLATFORMS =============
SOCIAL_PLATFORMS = [
    'twitter',
    'facebook',
    'instagram',
    'whatsapp',
    'reddit',
    'linkedin',
    'tiktok',
    'telegram'
]
