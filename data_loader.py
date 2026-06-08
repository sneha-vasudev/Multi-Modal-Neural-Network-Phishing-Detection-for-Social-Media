"""
Data Loading and Preprocessing Module
Handles loading social media posts from multiple platforms
Author: Sneha Vasudev
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List
from PIL import Image
import warnings

warnings.filterwarnings('ignore')

from config import DATASET_PATHS, SOCIAL_PLATFORMS, LABELS


class SocialMediaDataLoader:
    """Load and preprocess social media posts from multiple platforms"""
    
    @staticmethod
    def load_platform_data(platform: str, path: Path) -> pd.DataFrame:
        """Load data from specific social media platform"""
        
        try:
            df = pd.read_csv(path, on_bad_lines='skip')
            df['platform'] = platform
            return df
        except FileNotFoundError:
            print(f"⚠️ Dataset not found: {path}")
            return pd.DataFrame()
    
    @staticmethod
    def standardize_columns(df: pd.DataFrame, platform: str) -> pd.DataFrame:
        """
        Standardize column names across different platforms
        Different platforms have different column naming conventions
        """
        
        column_mapping = {
            'twitter': {
                'tweet': 'text', 'text': 'text',
                'likes': 'engagement_likes',
                'retweets': 'engagement_shares',
                'user_followers': 'follower_count',
                'created_at': 'timestamp',
                'is_phishing': 'label',
            },
            'facebook': {
                'post': 'text', 'message': 'text',
                'likes': 'engagement_likes',
                'shares': 'engagement_shares',
                'page_followers': 'follower_count',
                'created_time': 'timestamp',
            },
            'instagram': {
                'caption': 'text',
                'likes': 'engagement_likes',
                'comments': 'engagement_comments',
                'followers': 'follower_count',
                'is_phishing': 'label',
            },
            'whatsapp': {
                'message': 'text',
                'sender': 'author',
                'timestamp': 'timestamp',
            },
            'reddit': {
                'title': 'text',
                'upvotes': 'engagement_likes',
                'comments': 'engagement_comments',
                'author_karma': 'author_score',
            }
        }
        
        if platform in column_mapping:
            df = df.rename(columns=column_mapping[platform])
        
        return df
    
    @staticmethod
    def extract_image_features(image_path: str) -> Dict:
        """Extract basic image features"""
        
        try:
            img = Image.open(image_path)
            return {
                'image_width': img.width,
                'image_height': img.height,
                'image_mode': img.mode,
                'image_size_kb': Path(image_path).stat().st_size / 1024,
            }
        except Exception as e:
            return {}
    
    @staticmethod
    def extract_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
        """Extract metadata features from posts"""
        
        features = pd.DataFrame()
        
        # Engagement metrics
        features['engagement_likes'] = df.get('engagement_likes', 0).fillna(0).astype(int)
        features['engagement_shares'] = df.get('engagement_shares', 0).fillna(0).astype(int)
        features['engagement_comments'] = df.get('engagement_comments', 0).fillna(0).astype(int)
        
        # Calculate engagement rate
        total_engagement = features['engagement_likes'] + features['engagement_shares'] + features['engagement_comments']
        features['engagement_rate'] = total_engagement / (df.get('follower_count', 1).fillna(1).astype(int) + 1)
        
        # Account features
        features['follower_count'] = df.get('follower_count', 0).fillna(0).astype(int)
        features['account_age'] = df.get('account_age_days', 0).fillna(0).astype(int)
        
        # Post features
        features['post_length'] = df.get('text', '').str.len().fillna(0).astype(int)
        features['word_count'] = df.get('text', '').str.split().str.len().fillna(0).astype(int)
        features['url_count'] = df.get('text', '').str.count(r'http\S+|www\S+').fillna(0).astype(int)
        features['hashtag_count'] = df.get('text', '').str.count(r'#\w+').fillna(0).astype(int)
        features['mention_count'] = df.get('text', '').str.count(r'@\w+').fillna(0).astype(int)
        
        return features
    
    @classmethod
    def load_all_platforms(cls) -> pd.DataFrame:
        """Load and combine data from all platforms"""
        
        dataframes = []
        
        for platform in SOCIAL_PLATFORMS:
            path = DATASET_PATHS.get(platform.lower())
            
            if path and path.exists():
                print(f"Loading {platform}...")
                df = cls.load_platform_data(platform, path)
                
                if len(df) > 0:
                    df = cls.standardize_columns(df, platform)
                    dataframes.append(df)
                    print(f"  ✓ {len(df)} posts from {platform}")
        
        if not dataframes:
            print("⚠️ No datasets found. Creating sample data...")
            return cls.create_sample_data()
        
        combined_df = pd.concat(dataframes, ignore_index=True)
        print(f"\n✓ Total posts: {len(combined_df)}")
        
        return combined_df
    
    @staticmethod
    def create_sample_data(n_samples: int = 1000) -> pd.DataFrame:
        """Create sample synthetic data for testing"""
        
        np.random.seed(42)
        
        data = {
            'text': [f'Sample post {i}' for i in range(n_samples)],
            'platform': np.random.choice(SOCIAL_PLATFORMS, n_samples),
            'label': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
            'engagement_likes': np.random.randint(0, 1000, n_samples),
            'engagement_shares': np.random.randint(0, 500, n_samples),
            'follower_count': np.random.randint(100, 100000, n_samples),
        }
        
        return pd.DataFrame(data)
    
    @staticmethod
    def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values appropriately"""
        
        # Text field
        df['text'] = df['text'].fillna('').astype(str)
        
        # Numerical fields
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df[numerical_cols] = df[numerical_cols].fillna(0)
        
        # Label field
        if 'label' in df.columns:
            df['label'] = df['label'].fillna(0).astype(int)
        
        return df
    
    @staticmethod
    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate posts"""
        
        initial_count = len(df)
        df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
        removed = initial_count - len(df)
        
        if removed > 0:
            print(f"  Removed {removed} duplicate posts")
        
        return df
    
    @classmethod
    def prepare_data(cls, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete data preparation pipeline
        
        Returns:
            Prepared dataframe and metadata
        """
        
        print("\n[Data Preparation Pipeline]")
        
        print("Step 1: Handling missing values...")
        df = cls.handle_missing_values(df)
        
        print("Step 2: Removing duplicates...")
        df = cls.remove_duplicates(df)
        
        print("Step 3: Extracting metadata features...")
        metadata_features = cls.extract_metadata_features(df)
        df = pd.concat([df, metadata_features], axis=1)
        
        print("Step 4: Platform distribution...")
        platform_dist = df['platform'].value_counts()
        for platform, count in platform_dist.items():
            pct = count / len(df) * 100
            print(f"  {platform}: {count} ({pct:.1f}%)")
        
        # Label distribution
        if 'label' in df.columns:
            label_dist = df['label'].value_counts()
            print("\nStep 5: Label distribution...")
            for label, count in label_dist.items():
                pct = count / len(df) * 100
                label_name = 'phishing' if label == 1 else 'legitimate'
                print(f"  {label_name}: {count} ({pct:.1f}%)")
        
        metadata = {
            'total_samples': len(df),
            'platforms': df['platform'].unique().tolist(),
            'platform_distribution': platform_dist.to_dict(),
            'features': df.columns.tolist(),
        }
        
        if 'label' in df.columns:
            metadata['label_distribution'] = label_dist.to_dict()
        
        print("\n✓ Data preparation complete!")
        
        return df, metadata


class ImageProcessor:
    """Process and extract features from images in posts"""
    
    @staticmethod
    def load_image(image_path: str) -> Image.Image:
        """Load image from file"""
        try:
            return Image.open(image_path)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    @staticmethod
    def resize_image(image: Image.Image, size: Tuple[int, int]) -> Image.Image:
        """Resize image to standard size"""
        return image.resize(size)
    
    @staticmethod
    def extract_basic_features(image: Image.Image) -> Dict:
        """Extract basic image statistics"""
        
        img_array = np.array(image)
        
        return {
            'width': image.width,
            'height': image.height,
            'aspect_ratio': image.width / image.height,
            'mean_brightness': img_array.mean(),
            'std_brightness': img_array.std(),
            'color_channels': len(img_array.shape),
        }


def load_and_prepare_social_media_data() -> Tuple[pd.DataFrame, Dict]:
    """Load all social media datasets and prepare for training"""
    
    loader = SocialMediaDataLoader()
    
    print("Loading social media datasets...")
    df = loader.load_all_platforms()
    
    print("\nPreparing data...")
    df, metadata = loader.prepare_data(df)
    
    return df, metadata


if __name__ == "__main__":
    # Test data loading
    print("Testing Data Loader...")
    df, metadata = load_and_prepare_social_media_data()
    print("\nData shape:", df.shape)
    print("\nMetadata:", metadata)
    print("\nSample data:")
    print(df[['text', 'platform', 'label']].head())
