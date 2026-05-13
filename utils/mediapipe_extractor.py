# utils/mediapipe_extractor.py
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

class HandLandmarkExtractor:
    def __init__(self, static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5):
        self.hands = mp_hands.Hands(static_image_mode=static_image_mode,
                                    max_num_hands=max_num_hands,
                                    min_detection_confidence=min_detection_confidence,
                                    min_tracking_confidence=0.5)

    def extract(self, frame):
        """
        Returns flattened landmarks array shape (42,) for two hands (21 each).
        If a hand is missing, fills with zeros. Also returns annotated frame (for debug).
        """
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(image)
        h, w, _ = frame.shape
        hand_landmarks = []
        if results.multi_hand_landmarks:
            # sort by x coordinate to keep ordering consistent (left/right)
            hands = sorted(results.multi_hand_landmarks, key=lambda lm: np.mean([p.x for p in lm.landmark]))
            for lm in hands[:2]:
                coords = []
                for p in lm.landmark:
                    coords.extend([p.x, p.y, p.z])
                hand_landmarks.append(coords)
        # pad if <2 hands
        while len(hand_landmarks) < 2:
            hand_landmarks.append([0.0] * 63)
        flattened = np.concatenate(hand_landmarks)  # shape (126,) if 2 hands x 21 x 3
        return flattened, results

    def draw(self, frame, results):
        if results and results.multi_hand_landmarks:
            for handLms in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
        return frame
