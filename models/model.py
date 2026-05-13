# models/model.py
import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(seq_len=30, feat_dim=126, n_classes=50):
    """
    Simple CNN-LSTM hybrid:
    - TimeDistributed Dense to compress per-frame features
    - LSTM for temporal modelling
    - Dense softmax
    """
    inp = layers.Input(shape=(seq_len, feat_dim), name='input_seq')
    x = layers.TimeDistributed(layers.Dense(128, activation='relu'))(inp)
    x = layers.TimeDistributed(layers.Dropout(0.2))(x)
    x = layers.LSTM(128, return_sequences=False)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    m = build_model()
    m.summary()
