"""
Main Pipeline for Social Media Multimodal Phishing Detection
Complete training and evaluation workflow
Author: Sneha Vasudev
"""

import torch
import numpy as np
import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split

# Import modules
from config import (
    RANDOM_SEED, TRAINING_CONFIG, OUTPUT_DIR, MODEL_DIR,
    RESULTS_DIR
)
from data_loader import load_and_prepare_social_media_data
from feature_extraction import MultimodalFeatureExtractor
from models import MultimodalPhishingDetector
from training import PhishingDataset, MultimodalTrainer


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(args):
    """Main pipeline execution"""
    
    print("\n" + "="*80)
    print("SOCIAL MEDIA MULTIMODAL NEURAL NETWORK")
    print("Phishing Detection in Social Media Platforms")
    print("="*80)
    
    set_seed(RANDOM_SEED)
    
    # ========== STAGE 1: DATA LOADING ==========
    print("\n[STAGE 1: DATA LOADING]")
    print("-"*80)
    
    df, metadata = load_and_prepare_social_media_data()
    
    print(f"\n✓ Total samples: {len(df)}")
    print(f"✓ Platforms: {', '.join(metadata['platforms'])}")
    
    if 'label' in df.columns:
        print(f"✓ Label distribution:")
        for label, count in metadata['label_distribution'].items():
            pct = count / len(df) * 100
            label_name = 'Phishing' if label == 1 else 'Legitimate'
            print(f"    {label_name}: {count} ({pct:.1f}%)")
    
    # ========== STAGE 2: FEATURE EXTRACTION ==========
    print("\n[STAGE 2: MULTIMODAL FEATURE EXTRACTION]")
    print("-"*80)
    
    extractor = MultimodalFeatureExtractor()
    
    # Prepare texts for embedding
    texts = df['text'].tolist()
    
    # Extract features
    features = extractor.extract_all_modalities(
        df=df,
        texts=texts,
        images=None  # Add image loading if available
    )
    
    # ========== STAGE 3: PREPARE DATASETS ==========
    print("\n[STAGE 3: DATASET PREPARATION]")
    print("-"*80)
    
    # Extract labels
    if 'label' in df.columns:
        labels = df['label'].values
    else:
        print("⚠️ No labels found. Using random labels for demo.")
        labels = np.random.randint(0, 2, len(df))
    
    # Train-test split
    X_train_idx, X_test_idx = train_test_split(
        np.arange(len(df)),
        test_size=TRAINING_CONFIG['test_split'],
        random_state=RANDOM_SEED,
        stratify=labels
    )
    
    # Validation split from training
    train_size = int(len(X_train_idx) * (1 - TRAINING_CONFIG['val_split']))
    X_train_final_idx = X_train_idx[:train_size]
    X_val_idx = X_train_idx[train_size:]
    
    print(f"✓ Train set: {len(X_train_final_idx)} samples")
    print(f"✓ Validation set: {len(X_val_idx)} samples")
    print(f"✓ Test set: {len(X_test_idx)} samples")
    
    # Create datasets
    train_dataset = PhishingDataset(
        text_embeddings=features['text_embeddings'][X_train_final_idx],
        labels=labels[X_train_final_idx],
        image_embeddings=features.get('image_embeddings', [None])[X_train_final_idx] if 'image_embeddings' in features else None,
        metadata_features=features.get('metadata')[X_train_final_idx] if 'metadata' in features else None,
    )
    
    val_dataset = PhishingDataset(
        text_embeddings=features['text_embeddings'][X_val_idx],
        labels=labels[X_val_idx],
        image_embeddings=features.get('image_embeddings', [None])[X_val_idx] if 'image_embeddings' in features else None,
        metadata_features=features.get('metadata')[X_val_idx] if 'metadata' in features else None,
    )
    
    test_dataset = PhishingDataset(
        text_embeddings=features['text_embeddings'][X_test_idx],
        labels=labels[X_test_idx],
        image_embeddings=features.get('image_embeddings', [None])[X_test_idx] if 'image_embeddings' in features else None,
        metadata_features=features.get('metadata')[X_test_idx] if 'metadata' in features else None,
    )
    
    # Data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=TRAINING_CONFIG['batch_size'],
        shuffle=True,
        num_workers=0
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=TRAINING_CONFIG['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=TRAINING_CONFIG['batch_size'],
        shuffle=False,
        num_workers=0
    )
    
    # ========== STAGE 4: MODEL TRAINING ==========
    if args.train:
        print("\n[STAGE 4: MODEL TRAINING]")
        print("-"*80)
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Device: {device}")
        
        # Initialize model
        model = MultimodalPhishingDetector()
        trainer = MultimodalTrainer(model, device=device)
        
        # Train
        history = trainer.train(train_loader, val_loader)
        
        # Save model
        model_path = MODEL_DIR / "multimodal_phishing_detector.pt"
        trainer.save_model(model_path)
        
        # Save training history
        import json
        history_path = RESULTS_DIR / "training_history.json"
        
        # Convert numpy arrays to lists for JSON serialization
        history_json = {
            k: [float(v) for v in v] if isinstance(v, (list, np.ndarray)) else v
            for k, v in history.items()
        }
        
        with open(history_path, 'w') as f:
            json.dump(history_json, f, indent=2)
        
        print(f"✓ Training history saved to {history_path}")
    
    # ========== STAGE 5: MODEL EVALUATION ==========
    print("\n[STAGE 5: MODEL EVALUATION]")
    print("-"*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MultimodalPhishingDetector().to(device)
    
    if args.train:
        model.load_state_dict(torch.load(MODEL_DIR / "multimodal_phishing_detector.pt"))
    
    trainer = MultimodalTrainer(model, device=device)
    
    # Test evaluation
    test_results = trainer.evaluate(test_loader)
    
    print("\nTest Set Performance:")
    print("-"*80)
    print(f"Accuracy:  {test_results['accuracy']:.4f}")
    print(f"Precision: {test_results['precision']:.4f}")
    print(f"Recall:    {test_results['recall']:.4f}")
    print(f"F1 Score:  {test_results['f1']:.4f}")
    print(f"AUC-ROC:   {test_results['auc_roc']:.4f}")
    
    # Save results
    results_path = RESULTS_DIR / "test_results.txt"
    with open(results_path, 'w') as f:
        f.write("TEST SET EVALUATION RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(f"Accuracy:  {test_results['accuracy']:.4f}\n")
        f.write(f"Precision: {test_results['precision']:.4f}\n")
        f.write(f"Recall:    {test_results['recall']:.4f}\n")
        f.write(f"F1 Score:  {test_results['f1']:.4f}\n")
        f.write(f"AUC-ROC:   {test_results['auc_roc']:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(test_results['classification_report'])
    
    print(f"\n✓ Results saved to {results_path}")
    
    # ========== FINAL SUMMARY ==========
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"✓ Model saved to: {MODEL_DIR}")
    print(f"✓ Results saved to: {RESULTS_DIR}")
    print(f"\nKey Metrics:")
    print(f"  - F1 Score: {test_results['f1']:.4f}")
    print(f"  - AUC-ROC: {test_results['auc_roc']:.4f}")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Social Media Multimodal Phishing Detection"
    )
    
    parser.add_argument(
        '--train',
        action='store_true',
        default=True,
        help='Train the model'
    )
    
    parser.add_argument(
        '--no-train',
        dest='train',
        action='store_false',
        help='Skip training (only evaluate)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs'
    )
    
    args = parser.parse_args()
    
    try:
        main(args)
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
