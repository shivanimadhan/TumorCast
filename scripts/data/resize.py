import os
import numpy as np
from scipy.ndimage import zoom

def resize_image(target_shape: tuple[int, int, int], img: np.ndarray, order: int) -> np.ndarray:
    zoom_factors = tuple(t / o for t, o in zip(target_shape, img.shape))
    resized_img = zoom(img, zoom_factors, order=order)
    return resized_img

def save_image(output_path: str, file_name: str, img: np.ndarray):
    os.makedirs(output_path, exist_ok=True)
    full_path = os.path.join(output_path, file_name)
    np.save(full_path, img)

root = "/scratch/smadhan/lumiere/imaging/modified"
target_shape = (192, 224, 16)

for patient in os.listdir(root):
    patient_path = os.path.join(root, patient)
    for week in os.listdir(patient_path):
        week_path = os.path.join(patient_path, week)
        for file in os.listdir(week_path):
            if file.endswith(".npy"):
                img = np.load(os.path.join(week_path, file))

                order = 0 if "segmentation" in file else 1
                res_img = resize_image(target_shape, img, order)
                save_image(week_path, file, res_img)
                
