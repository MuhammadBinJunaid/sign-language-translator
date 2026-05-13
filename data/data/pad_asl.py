import numpy as np

def pad_asl(asl_seq_file="sequences_asl.npy", out_file="sequences_asl_padded.npy", target_len=30):
    X = np.load(asl_seq_file)
    print("Before padding:", X.shape)

    padded = []
    for seq in X:
        if len(seq) < target_len:
            # repeat last frame until length = target_len
            pad = np.tile(seq[-1], (target_len - len(seq), 1))
            seq = np.vstack([seq, pad])
        padded.append(seq)

    X_padded = np.array(padded)
    np.save(out_file, X_padded)
    print("✅ Saved padded:", out_file, X_padded.shape)

if __name__ == "__main__":
    pad_asl()
