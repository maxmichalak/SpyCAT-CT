import os
import tqdm
import nibabel as nib
import numpy as np


def load_nifti_image(file_path):

    image = nib.load(file_path)

    ### for same orientation
    image = nib.as_closest_canonical(image)
    image_data = image.get_fdata(dtype=np.float32)

    if image_data.ndim != 3:
        raise ValueError(f"Expected a 3D CT at {file_path}, but got shape {image_data.shape}.")

    if not np.isfinite(image_data).all():
        raise ValueError(f"CT contains NaN or infinite values: {file_path}")

    return image_data, image.affine.copy(), image.header.copy()


def window_image(image_data, window_min, window_max):

    np.clip(image_data, window_min, window_max, out=image_data)

    return image_data


def normalize_image(image_data, window_min, window_max):


    ### [0,1] normalization
    image_data -= window_min
    image_data /= window_max - window_min

    return image_data


def save_nifti_image(image_data, file_path, affine, header):

    output_directory = os.path.dirname(file_path)
    os.makedirs(output_directory, exist_ok=True)

    output_header = header.copy()
    output_header.set_data_dtype(np.float32)
    output_header.set_slope_inter(1.0, 0.0) ###if loaded later, should still be normalized

    output_image = nib.Nifti1Image(image_data.astype(np.float32, copy=False), affine, header=output_header)
    nib.save(output_image, file_path)


if __name__ == "__main__":
    input_path = r"data/raw"
    output_path = r"data/processed"

    window_min = -1000.0
    window_max = 400.0
    image_size = 512
    overwrite = False

    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise ValueError("Input and output directory must be different.")

    if not os.path.isdir(input_path):
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")

    patients = sorted(os.listdir(input_path))
    patient_directories = [patient for patient in patients if os.path.isdir(os.path.join(input_path, patient))]

    if not patient_directories:
        raise FileNotFoundError(f"No patient directories found in {input_path}")

    processed = 0
    skipped = 0

    for index, patient in  tqdm.tqdm(enumerate(patient_directories, start=1), total=len(patient_directories), desc="Preprocessing patients"):
        patient_path = os.path.join(input_path, patient)
        ct_path = os.path.join(patient_path, f"{patient}_CT.nii.gz")

        patient_output_path = os.path.join(output_path, patient)
        ct_output_path = os.path.join(patient_output_path, f"{patient}_CT_preproc.nii.gz")

        if not os.path.isfile(ct_path):
            raise FileNotFoundError(f"Expected CT file does not exist: {ct_path}")

        if os.path.exists(ct_output_path) and not overwrite:
            print(f"[{index}/{len(patient_directories)}] Skipping existing patient {patient}")
            skipped += 1
            continue

        print(f"[{index}/{len(patient_directories)}] Processing patient {patient}")

        ct, affine, header = load_nifti_image(ct_path)

        if ct.shape[0] != image_size or ct.shape[1] != image_size:
            raise ValueError(f"Expected image size {image_size}x{image_size} for patient {patient}, but got {ct.shape[0]}x{ct.shape[1]}.")

        ct_windowed = window_image(ct, window_min, window_max)
        ct_normalized = normalize_image(ct_windowed, window_min, window_max)

        save_nifti_image(ct_normalized, ct_output_path, affine, header)
        processed += 1

    print(
        f"Finished preprocessing: "
        f"{processed} processed, "
        f"{skipped} skipped. "
        f"Output: {output_path}"
    )
