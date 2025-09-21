import os
import numpy as np
import nibabel
from scipy.ndimage import zoom
from typing import Tuple

def process_image(file_path: str) -> np.ndarray:
    loaded_image = nibabel.load(file_path).get_fdata()
    return loaded_image

def resize_image(target_shape: tuple[int, int, int], img: np.ndarray, order: int) -> np.ndarray:
    zoom_factors = tuple(t / o for t, o in zip(target_shape, img.shape))
    resized_img = zoom(img, zoom_factors, order=order)
    return resized_img

def save_image(output_path: str, file_name: str, img: np.ndarray):
    os.makedirs(output_path, exist_ok=True)
    full_path = os.path.join(output_path, file_name)
    np.save(full_path, img)

def file_exists_in_dir(target_file: str, search_dir: str) -> bool:
    for root, dirs, files in os.walk(search_dir):
        if target_file in files:
            return True
    return False

def all_files_exist(file_list, path):
    return all(file_exists_in_dir(f, path) for f in file_list)


def main():
    root = "/scratch/smadhan/lumiere/imaging"
    seg = "HD-GLIO-AUTO-segmentation/native"
    orig = "original"
    mod = "modified"

    modality_to_seg = {"T1.nii.gz": "segmentation_T1_origspace.nii.gz",
                       "T2.nii.gz": "segmentation_T2_origspace.nii.gz",
                       "CT1.nii.gz": "segmentation_CT1_origspace.nii.gz",
                       "FLAIR.nii.gz": "segmentation_FLAIR_origspace.nii.gz"}

    orig_path = os.path.join(root, orig)
    mod_path = os.path.join(root, mod)
    
    patients = os.listdir(orig_path)
    for patient in patients:
        patient_path = os.path.join(orig_path, patient)
        weeks = os.listdir(patient_path)
        
        imgs = []
        for week in weeks:
            in_path = os.path.join(patient_path, week)
            seg_in_path = os.path.join(patient_path, week, seg)

            for mod_file, seg_file in modality_to_seg.items():
                mod_fp = os.path.join(in_path, mod_file)
                seg_fp = os.path.join(seg_in_path, seg_file)

                if os.path.exists(mod_fp) and os.path.exists(seg_fp):
                    img = process_image(mod_fp)
                    seg_img = process_image(seg_fp)

                    imgs.append([week, mod_file, img])
                    imgs.append([week, seg_file, seg_img])
                else: 
                    print(f"Skipping {mod_file} due to missing scan or seg")

        if not imgs:
            continue

        target_shape = imgs[0][2].shape
        for _, _, img in imgs:
            target_shape = tuple(min(s, t) for s, t in zip(img.shape, target_shape))

        for week, file, img in imgs:
            order = 0 if "segmentation" in file else 1
            res_img = resize_image(target_shape, img, order)

            if "segmentation" in file and "CT1" in file:
                name = "CT1_seg_resized.npy"
            elif "segmentation" in file and "T1" in file:
                name = "T1_seg_resized.npy"
            elif "segmentation" in file and "T2" in file:
                name = "T2_seg_resized.npy"
            elif "segmentation" in file and "FLAIR" in file:
                name = "FLAIR_seg_resized.npy"
            elif "CT1" in file:
                name = "CT1_resized.npy"
            elif "T1" in file:
                name = "T1_resized.npy"
            elif "T2" in file:
                name = "T2_resized.npy"
            elif "FLAIR" in file:
                name = "FLAIR_resized.npy"
            else:
                continue

            output_path = os.path.join(mod_path, patient, week)
            save_image(output_path, name, res_img)
    
if __name__ == "__main__":
    main()