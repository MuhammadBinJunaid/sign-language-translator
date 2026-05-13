import numpy as np
import os

def make_class_map():
    # Load original WLASL classes
    if os.path.exists("class_map.txt"):
        with open("class_map.txt") as f:
            wlasl_classes = [line.strip() for line in f]
    else:
        print("⚠️ class_map.txt not found, using placeholder names.")
        wlasl_classes = [f"wlasl_{i}" for i in range(100)]

    # Your ASL dataset folder names
    asl_classes = ["hello", "yes", "no", "thank you", "please"]

    # Merge them
    merged_classes = wlasl_classes + asl_classes

    # Save merged class map
    with open("class_map_merged.txt", "w") as f:
        for c in merged_classes:
            f.write(c + "\n")

    print("✅ Saved class_map_merged.txt with", len(merged_classes), "classes")

if __name__ == "__main__":
    make_class_map()
