from collections import OrderedDict
from pathlib import Path
import sys
import random

import nibabel as nib
import numpy as np
import torch

# Gemeinsame Burn-in-Erzeugung fuer Training und Auswertung.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from burn_in import BurnInAugmentation

IMAGE_SIZE = 512


def patient_id_from_path(ct_path):
    filename = Path(ct_path).name
    return filename.replace('_CT_preproc.nii.gz', '')


def validate_ct_geometry(ct_path, image_size=IMAGE_SIZE):


    ###check ct
    image = nib.load(str(ct_path))

    if len(image.shape) != 3:
        raise ValueError(f'Expected 3D CT, got {image.shape}: {ct_path}')
    if tuple(image.shape[:2]) != (image_size, image_size):
        raise ValueError(
            f'Expected {image_size}x{image_size} CT, got {image.shape[:2]}: '
            f'{ct_path}'
        )

    if image.shape[2] < 2:
        raise ValueError(f'At least two slices are required: {ct_path}')

    axis_codes = nib.aff2axcodes(image.affine)
    if axis_codes != ('R', 'A', 'S'):
        raise ValueError(
            f'Expected canonical RAS+ orientation, got {axis_codes}: '
            f'{ct_path}. Run preproc/preprocessing.py first.'
        )

    return image.shape


class NiftiSliceCache:


    ### cache for 8 open images and 32 slices
    def __init__(self, max_open_images=8, max_cached_slices=32):
        self.max_open_images = max_open_images
        self.max_cached_slices = max_cached_slices
        self.image_cache = OrderedDict()
        self.slice_cache = OrderedDict()

    def get_image(self, ct_path):
        path_key = str(Path(ct_path).resolve())


        ### check if image is already cached
        if path_key in self.image_cache:
            image = self.image_cache.pop(path_key)
            self.image_cache[path_key] = image
            return image

        image = nib.load(path_key)
        self.image_cache[path_key] = image


        ### if not, check if cache is full and remove the oldest image
        if len(self.image_cache) > self.max_open_images:
            self.image_cache.popitem(last=False)

        return image

    def get_slice(self, ct_path, slice_index):
        path_key = str(Path(ct_path).resolve())
        cache_key = (path_key, int(slice_index))


        ### check if slice is already cached
        if cache_key in self.slice_cache:
            image_slice = self.slice_cache.pop(cache_key)
            self.slice_cache[cache_key] = image_slice
            return image_slice.copy()

        image = self.get_image(path_key)
        if not 0 <= slice_index < image.shape[2]:
            raise IndexError(f'Slice {slice_index} outside volume with 'f'{image.shape[2]} slices.')


        ### only extract needed slice
        image_slice = np.asarray(image.dataobj[:, :, slice_index], dtype=np.float32)
        if not np.isfinite(image_slice).all():
            raise ValueError(f'NaN or infinite value in {ct_path}, slice {slice_index}.')

        image_slice = np.clip(image_slice, 0.0, 1.0)
        self.slice_cache[cache_key] = image_slice


        ###pop oldest slice if cache is full
        if len(self.slice_cache) > self.max_cached_slices:
            self.slice_cache.popitem(last=False)

        return image_slice.copy()


class ValidationTileDataset(torch.utils.data.Dataset):


    ### for validation of vqvae
    def __init__(self, subject_records, image_size=IMAGE_SIZE, is_training=False, seed=42):

        super(ValidationTileDataset, self).__init__()
        print('INIT VALIDATION TILE DATASET')

        self.subject_records = subject_records
        self.image_size = image_size
        self.is_training = is_training
        self.seed = seed

        ct_paths = self._extract_paths(self.subject_records)
        self.volume_shapes = self._init_volume_shapes(ct_paths)
        self.slice_cache = NiftiSliceCache()
        self.transform = BurnInAugmentation()

    def _extract_paths(self, subject_records):


        ### only get paths
        ct_paths = []
        for subject_record in subject_records:
            if subject_record['ct_path'] not in ct_paths:
                ct_paths.append(subject_record['ct_path'])
        return ct_paths

    def _init_volume_shapes(self, ct_paths):

        ###check ct headers
        volume_shapes = {}
        for ct_path in ct_paths:
            volume_shapes[ct_path] = validate_ct_geometry(ct_path, self.image_size)
        return volume_shapes

    def __len__(self):
        return len(self.subject_records)

    def __getitem__(self, index):

        subject_record = self.subject_records[index]
        ct_path = subject_record['ct_path']
        number_of_slices = self.volume_shapes[ct_path][2]


        ###always the middle slice for consistency in validation
        slice_index = number_of_slices // 2
        clean_slice = self.slice_cache.get_slice(ct_path, slice_index)
        image_slice = clean_slice.copy()
        burn_in_mask = np.zeros_like(clean_slice, dtype=bool)


        ###every patient is 2 times in the validation set, once with and once without burn-in
        if subject_record['force_synthetic_burn_in']:
            rng = random.Random(f'{self.seed}:{ct_path}:burn_in') ###always the same burn-in for the same patient
            image_slice, burn_in_mask = self.transform.transform(clean_slice, rng=rng)

        burn_in_label = int(burn_in_mask.any())

        return {
            'image': torch.from_numpy(image_slice).unsqueeze(0),
            'clean_image': torch.from_numpy(clean_slice).unsqueeze(0),
            'burn_in_mask': torch.from_numpy(burn_in_mask.astype(np.float32)).unsqueeze(0),
            'burn_in_label': burn_in_label,
            'subject_index': index,
            'patient_id': patient_id_from_path(ct_path),
            'slice_index': slice_index,
        }


class RandomTileDataset(torch.utils.data.Dataset):


    ###training
    def __init__(self, subject_records, image_size=IMAGE_SIZE, is_training=True, burn_in_probability=0.5):

        super(RandomTileDataset, self).__init__()
        print('INIT RANDOM TILE DATASET')

        self.subject_records = subject_records
        self.image_size = image_size
        self.is_training = is_training
        self.burn_in_probability = burn_in_probability

        ct_paths = self._extract_paths(self.subject_records)
        self.volume_shapes = self._init_volume_shapes(ct_paths)
        self.slice_cache = NiftiSliceCache()
        self.transform = BurnInAugmentation()

    def _extract_paths(self, subject_records):

        ct_paths = []
        for subject_record in subject_records:
            if subject_record['ct_path'] not in ct_paths:
                ct_paths.append(subject_record['ct_path'])
        return ct_paths

    def _init_volume_shapes(self, ct_paths):
        volume_shapes = {}
        for ct_path in ct_paths:
            volume_shapes[ct_path] = validate_ct_geometry(ct_path, self.image_size)
        return volume_shapes

    def _extract_random_slice(self, subject_record):
        ct_path = subject_record['ct_path']
        number_of_slices = self.volume_shapes[ct_path][2]

        for _ in range(20):
            slice_index = random.randrange(number_of_slices)
            image_slice = self.slice_cache.get_slice(ct_path, slice_index)

            return image_slice, slice_index

    def __len__(self):
        return len(self.subject_records)

    def __getitem__(self, index):

        ###take random slice
        subject_record = self.subject_records[index]
        clean_slice, slice_index = self._extract_random_slice(subject_record)
        image_slice = clean_slice.copy()
        burn_in_mask = np.zeros_like(clean_slice, dtype=bool)


        ###maybe create burn-in
        create_burn_in = self.is_training and random.random() < self.burn_in_probability
        if create_burn_in:
            image_slice, burn_in_mask = self.transform.transform(clean_slice, rng=random)

        burn_in_label = int(burn_in_mask.any())

        return {
            'image': torch.from_numpy(image_slice).unsqueeze(0),
            'clean_image': torch.from_numpy(clean_slice).unsqueeze(0),
            'burn_in_mask': torch.from_numpy(burn_in_mask.astype(np.float32)).unsqueeze(0),
            'burn_in_label': burn_in_label,
            'subject_index': index,
            'patient_id': patient_id_from_path(subject_record['ct_path']),
            'slice_index': slice_index,
        }
