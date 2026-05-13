# inference.py
import cv2
import numpy as np
import tensorflow as tf
from utils.mediapipe_extractor import HandLandmarkExtractor
from gtts import gTTS
import os, tempfile, platform
from collections import deque
import argparse

# Cross-platform audio player
def play_audio(path):
    if platform.system() == 'Windows':
        os.startfile(path)   # reliable for Windows
    elif platform.system() == 'Darwin':  # macOS
        os.system(f'afplay {path}')
    else:  # Linux
        os.system(f'mpg123 {path}')

# Smooth predictions with majority voting
def smooth_predictions(pred_deque):
    arr = np.array(pred_deque)
    vals, counts = np.unique(arr, return_counts=True)
    return vals[np.argmax(counts)]

def main(model_path='final_model.h5', seq_len=30, class_map=None):
    extractor = HandLandmarkExtractor()
    model = tf.keras.models.load_model(model_path)

    # Load class map
    if class_map is None:
        if os.path.exists('class_map.txt'):
            with open('class_map.txt') as f:
                class_map = [l.strip() for l in f.readlines()]
        else:
            class_map = [str(i) for i in range(model.output_shape[-1])]

    cap = cv2.VideoCapture(0)
    seq_buffer = deque(maxlen=seq_len)
    pred_buffer = deque(maxlen=10)
    last_spoken = ''

    # Open log file
    log_file = open("output_log.txt", "w", encoding="utf-8")

    print("🎥 Webcam running... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        vec, results = extractor.extract(frame)
        seq_buffer.append(vec)
        annotated = extractor.draw(frame.copy(), results)
        display_text = ''

        if len(seq_buffer) == seq_len:
            seq = np.array(seq_buffer)[None, ...]
            probs = model.predict(seq, verbose=0)[0]
            pred_idx = int(np.argmax(probs))
            pred_buffer.append(pred_idx)
            sm = smooth_predictions(pred_buffer)
            display_text = class_map[sm]

            # Speak if prediction changes
            if display_text != last_spoken:
                last_spoken = display_text
                print(f"🔊 Speaking: {display_text}")
                log_file.write(display_text + "\n")
                log_file.flush()

                # Generate speech
                tts = gTTS(display_text)
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                tts.save(tmp.name)
                play_audio(tmp.name)  # do not delete file

        # Show on screen
        cv2.putText(annotated, f'Pred: {display_text}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Sign2Text - Press q to quit', annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    log_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='final_model.h5')
    parser.add_argument('--seq_len', type=int, default=30)
    args = parser.parse_args()
    main(args.model, args.seq_len)
