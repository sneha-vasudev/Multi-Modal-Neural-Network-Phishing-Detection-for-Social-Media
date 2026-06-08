"""
Utility Functions
Helper functions for analysis, visualization, and reporting
Author: Sneha Vasudev
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List
import json
import pickle


class MetricsCalculator:
    """Calculate comprehensive metrics"""
    
    @staticmethod
    def calculate_per_platform_metrics(
        predictions: np.ndarray,
        labels: np.ndarray,
        platforms: List[str]
    ) -> Dict[str, Dict]:
        """Calculate metrics for each platform"""
        
        from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
        
        results = {}
        
        for platform in np.unique(platforms):
            mask = np.array(platforms) == platform
            
            platform_preds = predictions[mask]
            platform_labels = labels[mask]
            
            results[platform] = {
                'accuracy': accuracy_score(platform_labels, platform_preds),
                'precision': precision_score(platform_labels, platform_preds, zero_division=0),
                'recall': recall_score(platform_labels, platform_preds, zero_division=0),
                'f1': f1_score(platform_labels, platform_preds, zero_division=0),
                'samples': len(platform_labels),
            }
        
        return results


class Visualizer:
    """Create visualizations"""
    
    @staticmethod
    def plot_training_history(history: Dict, save_path: Path = None):
        """Plot training curves"""
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Loss
        axes[0].plot(history['train_loss'], label='Train', linewidth=2)
        axes[0].plot(history['val_loss'], label='Validation', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # F1 Score
        axes[1].plot(history['train_f1'], label='Train', linewidth=2)
        axes[1].plot(history['val_f1'], label='Validation', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('F1 Score')
        axes[1].set_title('F1 Score')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray, save_path: Path = None):
        """Plot confusion matrix"""
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        im = ax.imshow(cm, cmap='Blues')
        
        # Labels
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Legitimate', 'Phishing'])
        ax.set_yticklabels(['Legitimate', 'Phishing'])
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        ax.set_title('Confusion Matrix')
        
        # Add values
        for i in range(2):
            for j in range(2):
                text = ax.text(j, i, cm[i, j], ha="center", va="center",
                             color="white" if cm[i, j] > cm.max() / 2 else "black")
        
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        return fig
    
    @staticmethod
    def plot_platform_comparison(
        metrics: Dict[str, Dict],
        save_path: Path = None
    ):
        """Compare performance across platforms"""
        
        platforms = list(metrics.keys())
        f1_scores = [metrics[p]['f1'] for p in platforms]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars = ax.bar(platforms, f1_scores, color='steelblue', alpha=0.8)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom')
        
        ax.set_ylabel('F1 Score')
        ax.set_title('Performance Across Platforms')
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved to {save_path}")
        
        return fig


class ResultsExporter:
    """Export results in various formats"""
    
    @staticmethod
    def export_to_json(data: Dict, filepath: Path):
        """Export to JSON"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        print(f"✓ Exported to {filepath}")
        return filepath
    
    @staticmethod
    def export_to_csv(df: pd.DataFrame, filepath: Path):
        """Export to CSV"""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(filepath, index=False)
        print(f"✓ Exported to {filepath}")
        return filepath
    
    @staticmethod
    def export_predictions(
        predictions: np.ndarray,
        probabilities: np.ndarray,
        true_labels: np.ndarray,
        sample_ids: List[str],
        filepath: Path
    ):
        """Export predictions with confidence scores"""
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        df = pd.DataFrame({
            'sample_id': sample_ids,
            'true_label': true_labels,
            'prediction': predictions,
            'phishing_probability': probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0],
        })
        
        df.to_csv(filepath, index=False)
        print(f"✓ Predictions exported to {filepath}")
        return filepath


class DataProcessor:
    """Data processing utilities"""
    
    @staticmethod
    def balance_dataset(X: np.ndarray, y: np.ndarray) -> tuple:
        """Balance imbalanced dataset using random oversampling"""
        
        from imblearn.over_sampling import RandomOverSampler
        
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X.reshape(-1, 1), y)
        
        return X_resampled.squeeze(), y_resampled
    
    @staticmethod
    def create_stratified_split(
        X: np.ndarray,
        y: np.ndarray,
        train_size: float = 0.8,
        random_state: int = 42
    ) -> tuple:
        """Create stratified train-test split"""
        
        from sklearn.model_selection import train_test_split
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            train_size=train_size,
            random_state=random_state,
            stratify=y
        )
        
        return X_train, X_test, y_train, y_test


class Logger:
    """Logging utilities"""
    
    @staticmethod
    def log_experiment(
        experiment_name: str,
        metrics: Dict,
        filepath: Path = None
    ):
        """Log experiment results"""
        
        if filepath is None:
            filepath = Path('experiments.log')
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'a') as f:
            f.write("\n" + "="*70 + "\n")
            f.write(f"Experiment: {experiment_name}\n")
            f.write(f"Timestamp: {pd.Timestamp.now()}\n")
            f.write("-"*70 + "\n")
            
            for key, value in metrics.items():
                if isinstance(value, dict):
                    f.write(f"{key}:\n")
                    for k, v in value.items():
                        f.write(f"  {k}: {v}\n")
                else:
                    f.write(f"{key}: {value}\n")
        
        print(f"✓ Logged to {filepath}")


if __name__ == "__main__":
    print("Utils module imported successfully")
