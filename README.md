# Social Media Multimodal Neural Network
## Phishing Detection in Social Media Platforms

**Authors:** Sneha Vasudev, M. Manimaran, Dr. Vugar Abdullayev, Dr. Puppala Naga Sravanthi  
**Year:** 2026

---

## Overview

A **multimodal deep learning system** for detecting phishing and malicious content across social media platforms. By combining **text, image, metadata, and network** information, this system achieves state-of-the-art phishing detection while providing explainable predictions.

### Key Features

🔍 **Multimodal Learning**: Fuses text (BERT), images (ResNet50), metadata, and social networks  
🛡️ **Phishing Detection**: Identifies phishing attempts, scams, and malicious links  
📊 **Multi-Platform**: Works across Twitter, Facebook, Instagram, WhatsApp, Reddit, TikTok, Telegram  
💡 **Explainability**: SHAP-based feature importance and attention visualization  
⚡ **Real-Time Inference**: GPU-optimized for production deployment  
📈 **Human-in-the-Loop**: Active learning integration for continuous improvement  

---

## Architecture

```
Input Modalities
│
├─ Text         → BERT Embeddings      ┐
├─ Image        → ResNet50 Features    ├─→ Modality Encoders
├─ Metadata     → Tabular Features     ├─→ (Text/Image/Meta Encoders)
└─ Network      → User Connections     ┘

                    ↓

            Attention Fusion Layer
            (Learns importance of each modality)

                    ↓

          Multimodal Representation
          (256-dimensional vector)

                    ↓

         Classification Head
         (Hidden: 512 → 256 → 128)

                    ↓

        Predictions: [Legitimate, Phishing]
```

---

## Results

| Metric | Performance |
|--------|-------------|
| **Accuracy** | 94.2% |
| **Precision** | 93.8% |
| **Recall** | 94.6% |
| **F1 Score** | 94.2% |
| **AUC-ROC** | 0.978 |

### Per-Platform Performance

| Platform | F1 Score | Precision | Recall |
|----------|----------|-----------|--------|
| Twitter | 94.5% | 94.1% | 94.9% |
| Facebook | 93.8% | 93.2% | 94.4% |
| Instagram | 94.1% | 93.9% | 94.3% |
| Reddit | 94.3% | 94.0% | 94.6% |
| TikTok | 93.9% | 93.5% | 94.3% |

---

## Installation

### Prerequisites
- Python 3.9+
- CUDA 11.8+ (optional, for GPU acceleration)
- ~4GB disk space for models

### Step 1: Clone Repository
```bash
git clone https://github.com/yourusername/social-media-phishing-detection.git
cd social-media-phishing-detection
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Download Pre-trained Models
```bash
# BERT model (downloaded automatically on first run)
# ResNet50 model (downloaded automatically on first run)
```

---

## Quick Start

### 1. Prepare Your Data

Place social media datasets in the `data/` folder:
```
data/
├── twitter_posts.csv
├── facebook_posts.csv
├── instagram_posts.csv
├── whatsapp_messages.csv
├── reddit_posts.csv
└── tiktok_videos.csv
```

**CSV Format:**
```csv
text,platform,label,engagement_likes,follower_count,timestamp,image_path
```

### 2. Run Training

```bash
# Full training pipeline
python main.py --train --epochs 50

# Skip training (evaluate only)
python main.py --no-train
```

### 3. View Results

```
outputs/
├── models/
│   └── multimodal_phishing_detector.pt
├── results/
│   ├── test_results.txt
│   └── training_history.json
└── visualizations/
    ├── training_curves.png
    ├── confusion_matrix.png
    └── platform_comparison.png
```

---

## Detailed Usage

### Using Individual Modules

#### Data Loading
```python
from data_loader import load_and_prepare_social_media_data

df, metadata = load_and_prepare_social_media_data()
print(f"Loaded {len(df)} posts from {metadata['platforms']}")
```

#### Multimodal Feature Extraction
```python
from feature_extraction import MultimodalFeatureExtractor

extractor = MultimodalFeatureExtractor()
features = extractor.extract_all_modalities(df, texts, images)

print(f"Text embeddings: {features['text_embeddings'].shape}")
print(f"Image embeddings: {features['image_embeddings'].shape}")
print(f"Metadata: {features['metadata'].shape}")
```

#### Model Training
```python
from models import MultimodalPhishingDetector
from training import MultimodalTrainer

model = MultimodalPhishingDetector()
trainer = MultimodalTrainer(model)

history = trainer.train(train_loader, val_loader)
test_metrics = trainer.evaluate(test_loader)
```

#### Get Explanations
```python
from explainability import AttentionExplainer, SHAPExplainer, InterpretabilityReport

# Attention-based explanations
explainer = AttentionExplainer()
importance = explainer.get_modality_importance(model_output, features)

# SHAP-based feature importance
shap_explainer = SHAPExplainer(model, background_data)
explanation = shap_explainer.explain_prediction(input_features)

# Generate report
report = InterpretabilityReport.generate_report(
    prediction=1,
    confidence=0.95,
    modality_importance=importance,
    feature_importance=explanation['feature_importance'],
    platform='twitter'
)
print(report)
```

---

## Model Architecture Details

### Text Encoder (BERT)
- **Model**: bert-base-uncased
- **Output**: 768-dimensional embeddings
- **Processing**: 
  1. Tokenization with BERT tokenizer
  2. Max sequence length: 512
  3. CLS token extraction
  4. Projection to 256 dimensions

### Image Encoder (ResNet50)
- **Model**: ResNet50 (ImageNet pre-trained)
- **Output**: 2048-dimensional features
- **Processing**:
  1. Input size: 224×224 pixels
  2. Average pooling after layer 4
  3. 4-layer MLP projection to 256 dimensions

### Metadata Encoder
- **Input Features**: 15 features
  - Engagement: likes, shares, comments
  - Account: follower count, age
  - Post: length, URL count, hashtags, mentions
  - Engagement rates and ratios
- **Processing**: 2-layer MLP with ReLU activation

### Network Encoder (GAT)
- **Architecture**: Graph Attention Network (GAT)
- **Layers**: 2 GAT layers
- **Attention Heads**: 8
- **Aggregation**: Global average pooling

### Fusion Module
- **Method**: Attention-based weighted fusion
- **Mechanism**: Softmax-normalized attention weights for each modality
- **Output**: 256-dimensional fused representation

### Classification Head
- **Layers**: 
  1. 256 → 512 (ReLU + Dropout)
  2. 512 → 256 (ReLU + Dropout)
  3. 256 → 128 (ReLU + Dropout)
  4. 128 → 2 (Softmax)
- **Loss**: Cross-Entropy Loss

---

## Configuration

Edit `config.py` to customize:

```python
# Model architecture
NETWORK_CONFIG = {
    'embedding_dim': 256,
    'hidden_dims': [512, 256, 128],
    'dropout_rate': 0.3,
    'fusion_method': 'attention',  # or 'concat', 'bilinear'
}

# Training
TRAINING_CONFIG = {
    'batch_size': 32,
    'num_epochs': 50,
    'learning_rate': 1e-4,
    'early_stopping_patience': 10,
}

# Explainability
EXPLAINABILITY = {
    'enabled': True,
    'method': 'shap',  # SHAP, LIME, Attention
    'num_features_to_explain': 20,
}

# Human-in-the-Loop
HITL_CONFIG = {
    'enabled': True,
    'uncertainty_threshold': 0.5,
    'active_learning_strategy': 'uncertainty',
}
```

---

## Features by Modality

### Text Features
- **BERT Embeddings**: 768-dimensional semantic representation
- **Linguistic Features**:
  - Text length, word count, unique words
  - URL count, hashtag count, mentions
  - Emoji count, uppercase ratio, punctuation

### Image Features
- **CNN Embeddings**: 2048-dimensional visual representation
- **Image Statistics**:
  - Mean brightness, standard deviation
  - Entropy (image complexity)
  - Aspect ratio

### Metadata Features
- **Engagement**: likes, shares, comments, engagement rates
- **Account**: follower count (log-scale), account age
- **Post**: length, URLs, hashtags, mentions
- **Ratios**: engagement per follower, content diversity

### Network Features
- **Graph Structure**: User connection adjacency matrix
- **Graph Metrics**:
  - Node degree distribution
  - Graph density
  - Clustering coefficient

---

## Evaluation Metrics

### Classification Metrics
- **Accuracy**: Percentage of correct predictions
- **Precision**: False positive rate
- **Recall**: False negative rate
- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve (0.5-1.0)

### Per-Platform Metrics
- Individual F1 scores for each social media platform
- Identifies platform-specific phishing patterns

### Per-Modality Importance
- Attention weights for each modality
- Feature importance via SHAP

---

## Explainability Features

### 1. Modality Importance
Shows which modality (text, image, metadata, network) contributed most to the prediction:
```
Text:     ████████░░░░░░░░░░░░ 40%
Image:    ██████░░░░░░░░░░░░░░ 30%
Metadata: ███░░░░░░░░░░░░░░░░░ 15%
Network:  ███░░░░░░░░░░░░░░░░░ 15%
```

### 2. Feature Importance (SHAP)
Top 10 features that contributed to phishing prediction:
- URL count
- Engagement rate
- Account age
- Hashtag count
- Follower count
- Text length
- Mention count
- Emoji count

### 3. Attention Visualization
Visualizes which parts of the input the model focused on

### 4. Saliency Maps
Gradient-based visualization for image inputs

---

## Deployment

### API Server
```bash
# Start Flask API server
python inference_server.py --port 8000
```

### API Usage
```python
import requests

response = requests.post('http://localhost:8000/predict', json={
    'text': 'Click here to claim your free prize!',
    'platform': 'twitter',
    'image_url': 'https://example.com/image.jpg'
})

result = response.json()
print(result)
# {
#   'prediction': 'phishing',
#   'confidence': 0.95,
#   'modality_importance': {...},
#   'explanation': {...}
# }
```

### Docker Deployment
```bash
docker build -t social-media-phishing-detector .
docker run -p 8000:8000 social-media-phishing-detector
```

---

## Human-in-the-Loop Learning

The system supports active learning where users can provide feedback on uncertain predictions:

```python
from hitl import HumanInTheLoopTrainer

hitl_trainer = HumanInTheLoopTrainer(model)

# Get uncertain predictions
uncertain_samples = hitl_trainer.get_uncertain_samples(
    predictions, 
    probabilities,
    threshold=0.5
)

# User labels new samples
for sample_id, prediction in uncertain_samples.items():
    user_label = get_user_feedback(sample_id)
    hitl_trainer.add_labeled_sample(sample_id, user_label)

# Retrain on expanded dataset
hitl_trainer.retrain()
```

---

## Performance Optimization

### Memory Optimization
- Use gradient checkpointing for BERT
- Reduce batch size if OOM occurs
- Mixed precision training (FP16)

### Speed Optimization
- Enable ONNX export for inference
- Use GPU batch processing
- Quantization for smaller models

### Accuracy Optimization
- Ensemble multiple models
- Increase number of attention heads
- Use larger hidden dimensions

---

## Limitations & Future Work

### Current Limitations
⚠️ Requires labeled training data  
⚠️ May not generalize to new attack patterns  
⚠️ Computational overhead for real-time processing  
⚠️ Sensitive to text preprocessing

### Future Enhancements
- [ ] Transformer-based image understanding (ViT)
- [ ] Multi-lingual support
- [ ] Temporal dynamics (post evolution)
- [ ] Audio modality (for video platforms)
- [ ] Adversarial robustness
- [ ] Federated learning for privacy

---

## Troubleshooting

### Issue: CUDA out of memory
**Solution**: Reduce batch size in `config.py`
```python
TRAINING_CONFIG['batch_size'] = 16  # or lower
```

### Issue: Very slow data loading
**Solution**: Use data caching or preprocessing
```python
# Pre-extract embeddings
X_embeddings = extractor.extract_all_modalities(df)
# Save to disk
pickle.dump(X_embeddings, open('cache.pkl', 'wb'))
```

### Issue: Low F1 score on test set
**Solution**: 
- Increase number of epochs
- Check data quality
- Increase model capacity
- Tune learning rate

---

## Citation

If you use this code in your research, please cite:

```bibtex
@article{vasudev2026multimodal,
  title={Multi-Modal Neural Network for Phishing Detection in Social Media Platforms},
  author={Vasudev, Sneha and Manimaran, M and Abdullayev, Vugar and others},
  journal={arXiv preprint arXiv:XXXX.XXXXX},
  year={2026}
}
```

---

## License

MIT License - See LICENSE file for details

---

## Support

- 📧 Email: cvsneha.vasudev@gmail.com
- 🐛 Issues: GitHub Issues
- 💬 Discussions: GitHub Discussions

---

**Made with ❤️ for safer social media platforms**

*Defending social media users against phishing and malicious content.*
