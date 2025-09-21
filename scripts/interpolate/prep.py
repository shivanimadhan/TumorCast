import os
import numpy as np
from typing import List, Dict, Tuple

def form_training_triplets(root: str, patients: List[str]) -> Dict[str, List[Tuple[str, str, str]]]:
    triplets = {}

    for patient in patients:
        patient_path = os.path.join(root, patient)
        weeks = os.listdir(patient_path)

        weeks.sort()
        week_combos = []

        for i in range(1, len(weeks)-1):
            combo = (weeks[i-1], weeks[i], weeks[i+1])
            week_combos.append(combo)

        triplets[patient] = week_combos

    return triplets

def prep_training_data(root: str, triplets: Dict[str, List[Tuple[str, str, str]]]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    X = []
    y = []
    T1_file = "T1_resized.npy"

    for patient, weeks in triplets.items():
        for triplet in weeks:
           before = np.load(os.path.join(root, patient, triplet[0], T1_file))
           curr = np.load(os.path.join(root, patient, triplet[1], T1_file))
           after = np.load(os.path.join(root, patient, triplet[2], T1_file))

           stack = np.stack([before, after], axis=0)
           X.append(stack)
           y.append(curr)

    normalize(X)
    normalize(y)
    
    return X, y

def normalize(arr: List[np.ndarray]) -> List[np.ndarray]:
    for i in range(len(arr)):
        arr[i] = (arr[i] - arr[i].mean()) / (arr[i].std() + 1e-5)
    
    return arr