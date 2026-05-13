# organize_dataset.py
import os
import shutil

# Path where your images are currently dumped
SOURCE_DIR = "datasets/images/test"

# Path where we want to create sorted dataset
TARGET_DIR = "datasets_asl_common"

os.makedirs(TARGET_DIR, exist_ok=True)

for filename in os.listdir(SOURCE_DIR):
    if not (filename.endswith(".jpg") or filename.endswith(".png")):
        continue
    
    # Example: "hello.abc123.jpg" -> class_name = "hello"
    class_name = filename.split(".")[0]
    
    # Make folder for that class
    class_folder = os.path.join(TARGET_DIR, class_name)
    os.makedirs(class_folder, exist_ok=True)
    
    # Move file into correct folder
    src_path = os.path.join(SOURCE_DIR, filename)
    dst_path = os.path.join(class_folder, filename)
    shutil.move(src_path, dst_path)

print("✅ Dataset organized into folders inside", TARGET_DIR)
