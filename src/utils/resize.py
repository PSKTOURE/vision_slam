import cv2
import os

DATASET_PATH = "../images/room"
os.makedirs(f"{DATASET_PATH}/resized", exist_ok=True)

for filename in os.listdir(DATASET_PATH):
    if filename.endswith(("jpg", "png", "jpeg")):
        img = cv2.imread(f"{DATASET_PATH}/{filename}")
        img = cv2.resize(img, (620, 480))
        cv2.imwrite(f"{DATASET_PATH}/resized/{filename}", img)
        print(f"Resized {filename}")

print("Done")