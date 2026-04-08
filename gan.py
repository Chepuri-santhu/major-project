"""
Simple GAN for UPI Fraud Data Augmentation
Focused on generating ONLY fraud transactions to balance your dataset
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import pickle

# Suppress TensorFlow warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import warnings
warnings.filterwarnings('ignore')


class SimpleGAN:
    """Simple GAN for generating synthetic fraud transactions"""
    
    def __init__(self, input_dim):
        self.input_dim = input_dim
        self.noise_dim = 100
        
        # Build models
        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()
        
        # Compile discriminator
        self.discriminator.compile(
            optimizer=keras.optimizers.Adam(0.0002),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Build combined model
        self.discriminator.trainable = False
        noise = layers.Input(shape=(self.noise_dim,))
        fake_data = self.generator(noise)
        validity = self.discriminator(fake_data)
        
        self.combined = keras.Model(noise, validity)
        self.combined.compile(
            optimizer=keras.optimizers.Adam(0.0002),
            loss='binary_crossentropy'
        )
    
    def build_generator(self):
        """Generator: Noise -> Fake Transaction"""
        return keras.Sequential([
            layers.Dense(128, input_dim=self.noise_dim),
            layers.LeakyReLU(0.2),
            layers.BatchNormalization(),
            
            layers.Dense(256),
            layers.LeakyReLU(0.2),
            layers.BatchNormalization(),
            
            layers.Dense(512),
            layers.LeakyReLU(0.2),
            layers.BatchNormalization(),
            
            layers.Dense(self.input_dim, activation='sigmoid')
        ])
    
    def build_discriminator(self):
        """Discriminator: Transaction -> Real/Fake"""
        return keras.Sequential([
            layers.Dense(512, input_dim=self.input_dim),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),
            
            layers.Dense(256),
            layers.LeakyReLU(0.2),
            layers.Dropout(0.3),
            
            layers.Dense(1, activation='sigmoid')
        ])
    
    def train(self, X_real, epochs=3000, batch_size=16):
        """Train the GAN"""
        print(f"\n{'='*70}")
        print(f"Training GAN: {epochs} epochs, batch size {batch_size}")
        print(f"{'='*70}\n")
        
        for epoch in range(epochs):
            # Train Discriminator
            idx = np.random.randint(0, X_real.shape[0], batch_size)
            real_data = X_real[idx]
            
            noise = np.random.normal(0, 1, (batch_size, self.noise_dim))
            fake_data = self.generator.predict(noise, verbose=0)
            
            d_loss_real = self.discriminator.train_on_batch(real_data, np.ones((batch_size, 1)))
            d_loss_fake = self.discriminator.train_on_batch(fake_data, np.zeros((batch_size, 1)))
            d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
            
            # Train Generator
            noise = np.random.normal(0, 1, (batch_size, self.noise_dim))
            g_loss = self.combined.train_on_batch(noise, np.ones((batch_size, 1)))
            
            # Print progress
            if epoch % 500 == 0:
                print(f"Epoch {epoch:5d}/{epochs} | D Loss: {d_loss[0]:.4f}, Acc: {100*d_loss[1]:.1f}% | G Loss: {g_loss:.4f}")
        
        print(f"\n✓ Training complete!")
    
    def generate(self, n_samples):
        """Generate synthetic data"""
        noise = np.random.normal(0, 1, (n_samples, self.noise_dim))
        return self.generator.predict(noise, verbose=0)


def load_and_prepare_data(csv_path='upi_transactions_2024.csv'):
    """Load data and prepare for GAN training"""
    print(f"\n[1/3] Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df):,} transactions")
    
    # Filter only fraud transactions
    df_fraud = df[df['fraud_flag'] == 1].copy()
    print(f"✓ Found {len(df_fraud)} fraud transactions")
    
    if len(df_fraud) < 10:
        raise ValueError("Not enough fraud transactions to train GAN!")
    
    # Select features
    print(f"\n[2/3] Preparing features...")
    
    features = [
        'amount (INR)', 'hour_of_day', 'is_weekend',
        'transaction type', 'merchant_category', 'transaction_status',
        'sender_age_group', 'receiver_age_group',
        'device_type', 'network_type'
    ]
    
    df_fraud = df_fraud[features].copy()
    
    # Encode categoricals
    encoders = {}
    categorical_cols = [
        'transaction type', 'merchant_category', 'transaction_status',
        'sender_age_group', 'receiver_age_group',
        'device_type', 'network_type'
    ]
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_fraud[col] = le.fit_transform(df_fraud[col].astype(str))
        encoders[col] = le
    
    # Scale to [0, 1]
    print(f"\n[3/3] Scaling data...")
    scaler = MinMaxScaler()
    X = scaler.fit_transform(df_fraud)
    
    print(f"✓ Prepared data shape: {X.shape}")
    
    return X, scaler, encoders, features


def generate_synthetic_fraud(gan, scaler, encoders, features, n_samples=900):
    """Generate synthetic fraud transactions"""
    print(f"\n{'='*70}")
    print(f"Generating {n_samples} synthetic fraud transactions")
    print(f"{'='*70}\n")
    
    # Generate
    synthetic_scaled = gan.generate(n_samples)
    
    # Inverse scale
    synthetic = scaler.inverse_transform(synthetic_scaled)
    
    # Create DataFrame
    df_synthetic = pd.DataFrame(synthetic, columns=features)
    
    # Post-process numerical columns
    df_synthetic['amount (INR)'] = df_synthetic['amount (INR)'].clip(lower=50).round(2)
    df_synthetic['hour_of_day'] = df_synthetic['hour_of_day'].clip(0, 23).round().astype(int)
    df_synthetic['is_weekend'] = df_synthetic['is_weekend'].round().clip(0, 1).astype(int)
    
    # Decode categoricals
    categorical_cols = [
        'transaction type', 'merchant_category', 'transaction_status',
        'sender_age_group', 'receiver_age_group',
        'device_type', 'network_type'
    ]
    
    for col in categorical_cols:
        le = encoders[col]
        df_synthetic[col] = df_synthetic[col].round().clip(0, len(le.classes_) - 1).astype(int)
        df_synthetic[col] = le.inverse_transform(df_synthetic[col])
    
    # Add fraud flag
    df_synthetic['fraud_flag'] = 1
    
    print(f"✓ Generated {len(df_synthetic)} synthetic fraud transactions")
    
    # Show stats
    print(f"\nAmount range: ₹{df_synthetic['amount (INR)'].min():.2f} - ₹{df_synthetic['amount (INR)'].max():.2f}")
    print(f"Mean amount: ₹{df_synthetic['amount (INR)'].mean():.2f}")
    
    return df_synthetic


def augment_dataset(original_csv='upi_transactions_2024.csv', n_fraud_to_add=900):
    """
    Main function: Train GAN and augment dataset
    """
    print("=" * 70)
    print("UPI FRAUD DATA AUGMENTATION WITH GAN")
    print("=" * 70)
    
    # Load and prepare data
    X_fraud, scaler, encoders, features = load_and_prepare_data(original_csv)
    
    # Initialize GAN
    print(f"\n{'='*70}")
    print("Initializing GAN")
    print(f"{'='*70}")
    gan = SimpleGAN(input_dim=X_fraud.shape[1])
    print(f"✓ GAN initialized with {X_fraud.shape[1]} features")
    
    # Train GAN
    gan.train(X_fraud, epochs=3000, batch_size=16)
    
    # Generate synthetic fraud
    df_synthetic = generate_synthetic_fraud(gan, scaler, encoders, features, n_samples=n_fraud_to_add)
    
    # Load original data
    print(f"\n{'='*70}")
    print("Combining with original dataset")
    print(f"{'='*70}\n")
    
    df_original = pd.read_csv(original_csv)
    original_fraud = df_original['fraud_flag'].sum()
    
    print(f"Original dataset: {len(df_original):,} transactions, {original_fraud} fraud ({original_fraud/len(df_original)*100:.2f}%)")
    
    # Prepare synthetic data to match original format
    from datetime import datetime, timedelta
    
    # Add timestamp
    base_date = datetime(2024, 1, 1)
    df_synthetic['timestamp'] = [
        (base_date + timedelta(
            days=np.random.randint(0, 365),
            hours=int(row['hour_of_day']),
            minutes=np.random.randint(0, 60)
        )).strftime('%Y-%m-%d %H:%M:%S')
        for _, row in df_synthetic.iterrows()
    ]
    
    # Add transaction IDs
    max_id = int(df_original['transaction id'].str.replace('TXN', '').max())
    df_synthetic['transaction id'] = [f'TXN{max_id + i + 1:010d}' for i in range(len(df_synthetic))]
    
    # Add missing columns from original
    for col in df_original.columns:
        if col not in df_synthetic.columns:
            # Copy random values from fraud transactions in original
            df_synthetic[col] = np.random.choice(
                df_original[df_original['fraud_flag'] == 1][col].values,
                size=len(df_synthetic)
            )
    
    # Add day_of_week if missing
    if 'day_of_week' not in df_synthetic.columns:
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        df_synthetic['day_of_week'] = np.random.choice(days, size=len(df_synthetic))
    
    # Reorder columns to match original
    df_synthetic = df_synthetic[df_original.columns]
    
    # Combine
    df_augmented = pd.concat([df_original, df_synthetic], ignore_index=True)
    
    # Save
    output_file = 'upi_transactions_augmented.csv'
    df_augmented.to_csv(output_file, index=False)
    
    print(f"\n{'='*70}")
    print("✅ DATASET AUGMENTATION COMPLETE")
    print(f"{'='*70}")
    print(f"\nOriginal fraud cases:     {original_fraud:6d} ({original_fraud/len(df_original)*100:.2f}%)")
    print(f"Synthetic fraud added:    {len(df_synthetic):6d}")
    print(f"Total fraud cases:        {df_augmented['fraud_flag'].sum():6d} ({df_augmented['fraud_flag'].sum()/len(df_augmented)*100:.2f}%)")
    print(f"Total transactions:       {len(df_augmented):6,}")
    print(f"\n✓ Saved to: {output_file}")
    print(f"\n🎯 Fraud increased from {original_fraud/len(df_original)*100:.2f}% to {df_augmented['fraud_flag'].sum()/len(df_augmented)*100:.2f}%!")
    
    # Save GAN model and preprocessors
    print(f"\nSaving GAN model...")
    with open('gan_model.pkl', 'wb') as f:
        pickle.dump({
            'generator': gan.generator,
            'scaler': scaler,
            'encoders': encoders,
            'features': features
        }, f)
    print(f"✓ Saved to: gan_model.pkl")
    
    return df_augmented


if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║           UPI FRAUD DATA AUGMENTATION WITH GAN                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    
    This will:
    1. Load your dataset (99 fraud cases)
    2. Train a GAN on fraud transactions
    3. Generate 900 NEW fraud cases
    4. Create augmented dataset with ~1000 fraud cases
    5. Save as 'upi_transactions_augmented.csv'
    
    Expected time: 3-5 minutes
    """)
    
    # Run augmentation
    df_augmented = augment_dataset(
        original_csv='upi_transactions_2024.csv',
        n_fraud_to_add=900
    )
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\n1. Use 'upi_transactions_augmented.csv' for training")
    print("2. Retrain your fraud detection model:")
    print("   python train_model_final.py")
    print("3. Expect 60-80% fraud detection (vs 20% before)!")
    print("\n✅ Done!")