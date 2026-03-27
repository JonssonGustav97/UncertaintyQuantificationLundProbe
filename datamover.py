import os
import shutil

root = r"F:\dataset\LundProbe\lund-probe"

base = os.path.join(root, "basePart")
base1 = os.path.join(root, "basePart1")
extended = os.path.join(root, "extendedPart")
extended1 = os.path.join(root, "extendedPart1")


TARGET_SUBFOLDER = "MR_StorT2"
SOURCE_SUBFOLDER = "MR_StorT2\euro_probe"


def move_europrobe_contents(source_root, target_root):
    for patient in os.listdir(source_root):
        source_patient_path = os.path.join(source_root, patient)
        europrobe_path = os.path.join(source_patient_path, SOURCE_SUBFOLDER)

        target_patient_path = os.path.join(target_root, patient)
        mr_folder = os.path.join(target_patient_path, TARGET_SUBFOLDER)

        if not os.path.isdir(europrobe_path):
            print(f"⚠ No europrobe folder for {patient}, skipping.")
            continue

        if not os.path.isdir(mr_folder):
            print(f"⚠ No {TARGET_SUBFOLDER} folder for {patient}, skipping.")
            continue

        for item in os.listdir(europrobe_path):
            src_item = os.path.join(europrobe_path, item)
            dst_item = os.path.join(mr_folder, item)

            # Avoid overwriting
            if os.path.exists(dst_item):
                dst_item = os.path.join(mr_folder, f"moved_{item}")

            shutil.move(src_item, dst_item)

        print(f"✔ Moved europrobe contents for {patient}")


# Process both datasets
move_europrobe_contents(base1, base)
move_europrobe_contents(extended1, extended)

print("Done.")