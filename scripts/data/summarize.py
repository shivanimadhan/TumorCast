import os
import numpy as np

def main():
    num_patients = 0
    num_interp = 0
    num_T1 = 0
    num_T2 = 0
    num_CT1 = 0
    num_FLAIR = 0
    num_all = 0
    unique_weeks = []
    patient_weeks = {}
    modalities_per_timepoint = []

    root = "/scratch/smadhan/lumiere/imaging/modified"

    patients = os.listdir(root)
    for patient in patients:
        num_patients += 1
        num_weeks = 0
        patient_weeks[patient] = []
        patient_path = os.path.join(root, patient)

        weeks = os.listdir(patient_path)
        for week in weeks:
            num_weeks += 1
            week_path = os.path.join(patient_path, week)
            files = os.listdir(week_path)

            mods_present = []
            if "T1_resized.npy" in files and "T1_seg_resized.npy" in files:
                num_T1 += 1
                mods_present.append("T1")
            if "T2_resized.npy" in files and "T2_seg_resized.npy" in files:
                num_T2 += 1
                mods_present.append("T2")
            if "CT1_resized.npy" in files and "CT1_seg_resized.npy" in files:
                num_CT1 += 1
                mods_present.append("CT1")
            if "FLAIR_resized.npy" in files and "FLAIR_seg_resized.npy" in files:
                num_FLAIR += 1
                mods_present.append("FLAIR")
            if len(mods_present) == 4:
                num_all += 1
            if mods_present:  
                # print(patient, week, mods_present)
                modalities_per_timepoint.append((patient, week, mods_present))
            if week not in unique_weeks:
                unique_weeks.append(week)

            patient_weeks[patient].append(week)

        if num_weeks >= 2:
            num_interp += 1

if __name__ == "__main__":
    main()