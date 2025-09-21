import os
import random
from typing import List, Tuple

def normalize_week_name(week: str) -> str:
    name = week.split('-')[0] + '-' + week.split('-')[1]
    return name

def split_data(patients: List[str], seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    random.seed(seed)
    patients_shuffled = patients.copy()
    random.shuffle(patients_shuffled)

    n = len(patients_shuffled)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    train = patients_shuffled[:n_train]
    val = patients_shuffled[n_train:n_train + n_val]
    test = patients_shuffled[n_train + n_val:]

    return train, val, test

def filter_valid_patients(root: str) -> List[str]:
    valid_patients = []

    patients = os.listdir(root)
    for patient in patients:
        patient_path = os.path.join(root, patient)
        weeks = os.listdir(patient_path)

        valid = True
        if len(weeks) <= 2:
            valid = False
        if len(weeks) >= 3:
            unique_weeks = []

            for week in weeks:
                name = normalize_week_name(week)
                if name not in unique_weeks:
                    unique_weeks.append(name)

            if len(unique_weeks) < 3:
                valid = False

        if valid is True:
            valid_patients.append(patient)

    return valid_patients