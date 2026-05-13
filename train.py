# train.py
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from models.model import build_model
import argparse
import os

def main(sequences_path='sequences.npy', labels_path='labels.npy', seq_len=30, epochs=30, batch_size=32, out_model='final_model.h5'):
    # Load prepared dataset
    X = np.load(sequences_path)
    y = np.load(labels_path)

    print(f"📊 Loaded dataset: X={X.shape}, y={y.shape}, unique classes={len(np.unique(y))}")

    # Safe split
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=y
        )
    except ValueError as e:
        print(f"⚠️ Stratified split failed: {e}")
        print("👉 Falling back to random split without stratify.")
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.15, random_state=42, stratify=None
        )

    print(f"✅ Train set: {X_train.shape}, Val set: {X_val.shape}")

    # Build model
    n_classes = len(np.unique(y))
    model = build_model(seq_len=seq_len, feat_dim=X.shape[2], n_classes=n_classes)

    os.makedirs('checkpoints', exist_ok=True)
    cp = ModelCheckpoint('checkpoints/best_model.h5', save_best_only=True, monitor='val_accuracy', mode='max')
    es = EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True)

    # Train
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[cp, es],
        verbose=1
    )

    # Save final model
    model.save(out_model)
    print(f'✅ Training complete. Model saved as {out_model}')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq', default='sequences.npy')
    parser.add_argument('--labels', default='labels.npy')
    parser.add_argument('--seq_len', type=int, default=30)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--out_model', default='final_model.h5', help="Output model file name")
    args = parser.parse_args()

    main(args.seq, args.labels, args.seq_len, args.epochs, args.batch, args.out_model)
