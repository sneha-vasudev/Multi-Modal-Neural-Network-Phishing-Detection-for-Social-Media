"""
Explainability Module
SHAP-based explanations and attention visualization for phishing predictions
Author: Sneha Vasudev
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class AttentionExplainer:
    """Extract and visualize attention weights"""
    
    @staticmethod
    def get_modality_importance(
        model_output: Dict,
        modality_features: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Calculate importance scores for each modality
        Based on fusion attention weights
        """
        
        importance = {}
        
        for modality_name, features in modality_features.items():
            # L2 norm of features as proxy for importance
            importance[modality_name] = float(torch.norm(features).item())
        
        # Normalize
        total = sum(importance.values())
        importance = {k: v/total for k, v in importance.items()}
        
        return importance
    
    @staticmethod
    def visualize_modality_importance(importance: Dict[str, float]) -> str:
        """Create text visualization of modality importance"""
        
        sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        
        viz = "\nModality Importance:\n"
        viz += "=" * 50 + "\n"
        
        for modality, score in sorted_imp:
            bar_length = int(score * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            viz += f"{modality:<15} {bar} {score:.2%}\n"
        
        return viz


class SHAPExplainer:
    """SHAP-based explanations for feature importance"""
    
    def __init__(self, model: nn.Module, background_data: np.ndarray, num_samples: int = 100):
        self.model = model
        self.background_data = background_data
        self.num_samples = num_samples
        self.device = next(model.parameters()).device
    
    def explain_prediction(
        self,
        input_features: np.ndarray,
        feature_names: list,
        prediction_idx: int = 1  # Phishing class
    ) -> Dict:
        """
        Calculate SHAP values for a prediction
        
        Args:
            input_features: Input features (1, feature_dim)
            feature_names: Names of features
            prediction_idx: Class index to explain
        
        Returns:
            SHAP values and feature importance
        """
        
        try:
            import shap
        except ImportError:
            print("⚠️ SHAP not installed. Install with: pip install shap")
            return {}
        
        # Convert to torch tensors
        X_background = torch.FloatTensor(self.background_data).to(self.device)
        X_input = torch.FloatTensor(input_features).to(self.device)
        
        # Create SHAP explainer
        def predict_fn(x):
            x = torch.FloatTensor(x).to(self.device)
            with torch.no_grad():
                logits, _ = self.model(text_embeddings=x)
            return logits[:, prediction_idx].cpu().numpy()
        
        explainer = shap.KernelExplainer(predict_fn, self.background_data[:self.num_samples])
        shap_values = explainer.shap_values(input_features)
        
        # Feature importance
        feature_importance = {}
        for i, name in enumerate(feature_names):
            feature_importance[name] = float(np.abs(shap_values[i]).mean())
        
        # Sort by importance
        feature_importance = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        )
        
        return {
            'shap_values': shap_values,
            'feature_importance': feature_importance,
            'base_value': explainer.expected_value,
        }
    
    @staticmethod
    def visualize_feature_importance(
        feature_importance: Dict[str, float],
        top_k: int = 10
    ) -> str:
        """Visualize top K important features"""
        
        # Sort and select top K
        sorted_imp = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        viz = "\nTop Feature Importance:\n"
        viz += "=" * 50 + "\n"
        
        max_importance = max([v for _, v in sorted_imp])
        
        for feature, importance in sorted_imp:
            bar_length = int((importance / max_importance) * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            viz += f"{feature:<30} {bar} {importance:.4f}\n"
        
        return viz


class SaliencyMapGenerator:
    """Generate saliency maps for image inputs"""
    
    @staticmethod
    def compute_saliency(
        model: nn.Module,
        image_input: torch.Tensor,
        target_class: int = 1
    ) -> np.ndarray:
        """
        Compute gradient-based saliency map
        
        Args:
            model: Neural network model
            image_input: Image tensor (1, C, H, W)
            target_class: Class to explain
        
        Returns:
            Saliency map
        """
        
        image_input.requires_grad = True
        
        # Forward pass
        logits, _ = model(text_embeddings=image_input)
        
        # Backprop
        target_score = logits[0, target_class]
        target_score.backward()
        
        # Extract gradients
        saliency = image_input.grad.data.abs()
        saliency = saliency.max(dim=1)[0]  # Take max across channels
        
        return saliency.cpu().numpy()
    
    @staticmethod
    def visualize_saliency(saliency_map: np.ndarray) -> str:
        """ASCII visualization of saliency map"""
        
        # Normalize
        saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
        
        # Create ASCII representation
        chars = " .:-=+*#%@"
        height, width = saliency_map.shape
        
        # Resize for visualization
        viz_height = 20
        viz_width = 40
        step_h = height // viz_height
        step_w = width // viz_width
        
        viz = "\nSaliency Map:\n"
        viz += "=" * viz_width + "\n"
        
        for h in range(0, height, step_h):
            for w in range(0, width, step_w):
                if h < height and w < width:
                    intensity = saliency_map[h, w]
                    char_idx = int(intensity * (len(chars) - 1))
                    viz += chars[char_idx]
            viz += "\n"
        
        viz += "=" * viz_width + "\n"
        
        return viz


class InterpretabilityReport:
    """Generate comprehensive interpretability report"""
    
    @staticmethod
    def generate_report(
        prediction: int,
        confidence: float,
        modality_importance: Dict[str, float],
        feature_importance: Dict[str, float],
        platform: str
    ) -> str:
        """Generate human-readable interpretability report"""
        
        report = "\n" + "="*70 + "\n"
        report += "PHISHING DETECTION INTERPRETABILITY REPORT\n"
        report += "="*70 + "\n\n"
        
        # Prediction
        prediction_text = "⚠️  PHISHING DETECTED" if prediction == 1 else "✓ LEGITIMATE"
        report += f"Prediction: {prediction_text}\n"
        report += f"Confidence: {confidence:.2%}\n"
        report += f"Platform: {platform}\n\n"
        
        # Modality importance
        report += "MODALITY IMPORTANCE:\n"
        report += "-"*70 + "\n"
        
        sorted_modalities = sorted(
            modality_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        for modality, importance in sorted_modalities:
            bar_length = int(importance * 30)
            bar = "█" * bar_length + "░" * (30 - bar_length)
            report += f"  {modality:<15} {bar} {importance:.1%}\n"
        
        # Feature importance
        report += "\nTOP 5 FEATURE IMPORTANCE:\n"
        report += "-"*70 + "\n"
        
        top_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        for feature, importance in top_features:
            report += f"  {feature:<30} {importance:.4f}\n"
        
        # Recommendation
        report += "\nRECOMMENDATION:\n"
        report += "-"*70 + "\n"
        
        if prediction == 1:
            report += "  ⚠️  Recommended Actions:\n"
            report += "    1. Flag post for review\n"
            report += "    2. Block sharing for 24 hours\n"
            report += "    3. Notify platform moderators\n"
            report += "    4. Request user confirmation\n"
        else:
            report += "  ✓ Post appears safe.\n"
            report += "    No immediate action required.\n"
        
        report += "\n" + "="*70 + "\n"
        
        return report


if __name__ == "__main__":
    print("Explainability module imported successfully")
