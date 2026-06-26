import csv
import os, cv2
import numpy as np
import pandas as pd
import datetime
import time
from PIL import ImageTk, Image


# Train Image
def TrainImage(haarcasecade_path, trainimage_path, trainimagelabel_path):
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    detector = cv2.CascadeClassifier(haarcasecade_path)
    faces, Id = getImagesAndLables(trainimage_path)
    recognizer.train(faces, np.array(Id))
    recognizer.save(trainimagelabel_path)
    return "Image Trained successfully"


def getImagesAndLables(path):
    # Build list of image file paths under each student's directory
    subdirs = [os.path.join(path, d) for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    image_paths = [
        os.path.join(subdir, filename)
        for subdir in subdirs
        for filename in os.listdir(subdir)
        if filename.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    faces = []
    Ids = []
    for img_path in image_paths:
        try:
            # Extract enrollment ID primarily from parent directory name (e.g., "1_anuj")
            parent = os.path.basename(os.path.dirname(img_path))
            id_str = parent.split("_")[0]
            if not id_str.isdigit():
                # Fallback: try from filename pattern Name_Enrollment_#.jpg
                fname = os.path.basename(img_path)
                parts = fname.split("_")
                if len(parts) > 1 and parts[1].isdigit():
                    id_str = parts[1]
                else:
                    continue  # Skip files that don't conform
            enroll_id = int(id_str)

            pil_image = Image.open(img_path).convert("L")
            image_np = np.array(pil_image, "uint8")
            # Normalize and downscale to speed up LBPH training
            image_np = cv2.equalizeHist(image_np)
            image_np = cv2.resize(image_np, (200, 200), interpolation=cv2.INTER_AREA)
            faces.append(image_np)
            Ids.append(enroll_id)
        except Exception:
            # Skip unreadable or malformed files
            continue
    return faces, Ids
