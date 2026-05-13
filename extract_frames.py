# extract_frames.py
import cv2, os

def extract_frames_from_videos(root="datasets", frames_per_video=30):
    for cls in os.listdir(root):
        cls_path = os.path.join(root, cls)
        if not os.path.isdir(cls_path):
            continue
        for f in os.listdir(cls_path):
            if f.endswith(".mp4") or f.endswith(".avi"):
                video_path = os.path.join(cls_path, f)
                cap = cv2.VideoCapture(video_path)
                frame_count = 0
                vid_name = os.path.splitext(f)[0]
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_count += 1
                    if frame_count > frames_per_video:
                        break
                    out_name = f"{vid_name}_{frame_count:03d}.jpg"
                    out_path = os.path.join(cls_path, out_name)
                    cv2.imwrite(out_path, frame)
                cap.release()
                print(f"Extracted {frames_per_video} frames from {f}")

if __name__ == "__main__":
    extract_frames_from_videos()
