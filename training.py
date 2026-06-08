"""
Training Module
Training and evaluation of multimodal phishing detector
Author: Sneha Vasudev
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Dict, Tuple, Optional
from pathlib import Path
import time
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    roc_auc_score, classification_report, confusion_matrix
)
import warnings

warnings.filterwarnings('ignore')

from config import TRAINING_CONFIG, LOSS_WEIGHTS, HITL_CONFIG, CHECKPOINTING


class PhishingDataset(Dataset):
    """PyTorch dataset for phishing detection"""
    
    def __init__(
        self,
        text_embeddings: np.ndarray,
        labels: np.ndarray,
        image_embeddings: Optional[np.ndarray] = None,
        metadata_features: Optional[np.ndarray] = None,
        network_features: Optional[np.ndarray] = None,
    ):
        self.text_embeddings = torch.FloatTensor(text_embeddings)
        self.labels = torch.LongTensor(labels)
        self.image_embeddings = torch.FloatTensor(image_embeddings) if image_embeddings is not None else None
        self.metadata_features = torch.FloatTensor(metadata_features) if metadata_features is not None else None
        self.network_features = torch.FloatTensor(network_features) if network_features is not None else None
    
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Dict:
        item = {
            'text_embeddings': self.text_embeddings[idx],
            'label': self.labels[idx],
        }
        
        if self.image_embeddings is not None:
            item['image_embeddings'] = self.image_embeddings[idx]
        
        if self.metadata_features is not None:
            item['metadata_features'] = self.metadata_features[idx]
        
        if self.network_features is not None:
            item['network_features'] = self.network_features[idx]
        
        return item


class MultimodalTrainer:
    """Trainer for multimodal phishing detector"""
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = device
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_f1': [],
            'val_f1': [],
            'learning_rate': [],
        }
        self.best_val_f1 = 0
        self.patience_counter = 0
    
    def setup_optimizer(self) -> optim.Optimizer:
        """Setup optimizer"""
        return optim.AdamW(
            self.model.parameters(),
            lr=TRAINING_CONFIG['learning_rate'],
            weight_decay=TRAINING_CONFIG['weight_decay']
        )
    
    def setup_scheduler(self, optimizer: optim.Optimizer, num_batches: int):
        """Setup learning rate scheduler"""
        from torch.optim.lr_scheduler import CosineAnnealingLR
        
        num_steps = TRAINING_CONFIG['num_epochs'] * num_batches
        return CosineAnnealingLR(optimizer, T_max=num_steps)
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        scheduler
    ) -> Tuple[float, float]:
        """Train for one epoch"""
        
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        for batch in train_loader:
            # Move to device
            labels = batch['label'].to(self.device)
            text_embeddings = batch['text_embeddings'].to(self.device)
            
            image_embeddings = (
                batch['image_embeddings'].to(self.device) 
                if 'image_embeddings' in batch and batch['image_embeddings'] is not None 
                else None
            )
            metadata_features = (
                batch['metadata_features'].to(self.device)
                if 'metadata_features' in batch and batch['metadata_features'] is not None
                else None
            )
            
            # Forward pass
            logits, _ = self.model(
                text_embeddings=text_embeddings,
                image_embeddings=image_embeddings,
                metadata_features=metadata_features
            )
            
            # Loss
            loss = nn.CrossEntropyLoss()(logits, labels)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            # Metrics
            total_loss += loss.item()
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(train_loader)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        return avg_loss, f1
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float, Dict]:
        """Validate model"""
        
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                labels = batch['label'].to(self.device)
                text_embeddings = batch['text_embeddings'].to(self.device)
                
                image_embeddings = (
                    batch['image_embeddings'].to(self.device)
                    if 'image_embeddings' in batch and batch['image_embeddings'] is not None
                    else None
                )
                metadata_features = (
                    batch['metadata_features'].to(self.device)
                    if 'metadata_features' in batch and batch['metadata_features'] is not None
                    else None
                )
                
                logits, _ = self.model(
                    text_embeddings=text_embeddings,
                    image_embeddings=image_embeddings,
                    metadata_features=metadata_features
                )
                
                loss = nn.CrossEntropyLoss()(logits, labels)
                total_loss += loss.item()
                
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1,
        }
        
        return avg_loss, f1, metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict:
        """
        Complete training loop
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        
        Returns:
            Training history
        """
        
        optimizer = self.setup_optimizer()
        scheduler = self.setup_scheduler(optimizer, len(train_loader))
        
        print("\n" + "="*70)
        print("TRAINING MULTIMODAL PHISHING DETECTOR")
        print("="*70 + "\n")
        
        for epoch in range(TRAINING_CONFIG['num_epochs']):
            t0 = time.time()
            
            # Train
            train_loss, train_f1 = self.train_epoch(train_loader, optimizer, scheduler)
            
            # Validate
            val_loss, val_f1, val_metrics = self.validate(val_loader)
            
            epoch_time = time.time() - t0
            
            # Logging
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_f1'].append(train_f1)
            self.history['val_f1'].append(val_f1)
            self.history['learning_rate'].append(optimizer.param_groups[0]['lr'])
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"Epoch {epoch+1}/{TRAINING_CONFIG['num_epochs']} | "
                    f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                    f"Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f} | "
                    f"Time: {epoch_time:.1f}s"
                )
            
            # Early stopping
            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= TRAINING_CONFIG['early_stopping_patience']:
                    print(f"\nEarly stopping at epoch {epoch+1}")
                    break
        
        print("\n✓ Training complete!")
        print(f"Best validation F1: {self.best_val_f1:.4f}")
        
        return self.history
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Comprehensive evaluation on test set"""
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_proba = []
        
        with torch.no_grad():
            for batch in test_loader:
                labels = batch['label'].to(self.device)
                text_embeddings = batch['text_embeddings'].to(self.device)
                
                image_embeddings = (
                    batch['image_embeddings'].to(self.device)
                    if 'image_embeddings' in batch and batch['image_embeddings'] is not None
                    else None
                )
                metadata_features = (
                    batch['metadata_features'].to(self.device)
                    if 'metadata_features' in batch and batch['metadata_features'] is not None
                    else None
                )
                
                logits, _ = self.model(
                    text_embeddings=text_embeddings,
                    image_embeddings=image_embeddings,
                    metadata_features=metadata_features
                )
                
                proba = torch.softmax(logits, dim=1)
                preds = logits.argmax(dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_proba.extend(proba[:, 1].cpu().numpy())  # Phishing probability
        
        results = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0),
            'auc_roc': roc_auc_score(all_labels, all_proba),
            'classification_report': classification_report(all_labels, all_preds),
            'confusion_matrix': confusion_matrix(all_labels, all_preds),
        }
        
        return results
    
    def save_model(self, filepath: Path):
        """Save model checkpoint"""
        torch.save(self.model.state_dict(), filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath: Path):
        """Load model checkpoint"""
        self.model.load_state_dict(torch.load(filepath))
        print(f"✓ Model loaded from {filepath}")


if __name__ == "__main__":
    print("Training module imported successfully")
