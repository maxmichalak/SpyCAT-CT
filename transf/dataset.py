import torch
import nibabel as nib
import numpy as np
import random
import gzip
import warnings

try:
    from indexed_gzip import ZranError
except ImportError:
    _INDEXED_GZIP_ERRORS = ()
else:
    _INDEXED_GZIP_ERRORS = (ZranError,)


IMAGE_SIZE = 512
### number of bins for z position token
Z_POSITION_BINS = 32


def _neighbor_slice_index(target_slice, number_of_slices):
    if not 0 <= target_slice < number_of_slices - 1:
        raise ValueError("Target must have a superior neighboring slice.")
    return target_slice + 1


def _extract_slice(image, index):
    try:
        data = np.asarray(image.dataobj[:, :, index], dtype=np.float32)
    except _INDEXED_GZIP_ERRORS:
        # Retry with an independent reader; preserve the proxy's on-disk scaling
        # and offset (the loaded image header may have consumed these values).
        proxy = image.dataobj
        path = image.get_filename()
        if path is None or not str(path).lower().endswith('.gz'):
            raise
        warnings.warn(
            f"indexed_gzip failed for {path}, slice {index}; retrying with gzip.",
            RuntimeWarning,
            stacklevel=2,
        )
        try:
            with gzip.open(path, 'rb') as stream:
                fallback = nib.arrayproxy.ArrayProxy(
                    stream,
                    (proxy.shape, proxy.dtype, proxy.offset, proxy.slope, proxy.inter),
                    order=proxy.order,
                )
                data = np.asarray(fallback[:, :, index], dtype=np.float32)
        except (OSError, EOFError, ValueError) as exc:
            raise OSError(f"Unable to read CT {path}, slice {index}, with gzip fallback.") from exc
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite CT values in slice {index}.")

    return torch.from_numpy(np.clip(data, 0, 1).copy()).unsqueeze(0) ###normalize


def _z_position_bin(target_slice, number_of_slices):
    ### build postition tokens 
    if not 0 <= target_slice < number_of_slices:
        raise ValueError('Target slice is outside the volume.')

    ### normalize slice index to [0, 1] and then scale to [0, Z_POSITION_BINS - 1]
    ### Z_POSITION_BINS = 32
    relative_z = target_slice / max(number_of_slices - 1, 1)
    return torch.tensor([round(relative_z * (Z_POSITION_BINS - 1))], dtype=torch.long)


def _help_extract_neighbors(image, target_slice):
    ### extract neighbour slice 
    neighbor_slice = _neighbor_slice_index(target_slice, image.shape[2])
    neighbor_image = _extract_slice(image, neighbor_slice)

    ### [number of neighbors, channels, height, width].
    return torch.stack([neighbor_image])


class ValidationPairDataset(torch.utils.data.Dataset):

    def __init__(self, subject_boxes):
        super(ValidationPairDataset, self).__init__()

        self.subject_boxes = subject_boxes # {"seq": "Patient001_CT_preproc.nii.gz", "seg": None, "not_healthy": 0, "weight": 1.0}
        self.training = False
        self.sample_positions = []

        paths_nii = self._extract_paths(self.subject_boxes)
        self.ram_dict_nii = self._init_ram_dict(paths_nii)

        self.global_subject_idx = 0
        if self.subject_boxes:
            self.set_global_subject_idx(0)

    def _extract_paths(self, subject_boxes):
        paths_nii = []
        for subject in subject_boxes:
            path_nii = str(subject['seq'])
            if path_nii not in paths_nii:
                paths_nii.append(path_nii)
        return paths_nii

    def _init_ram_dict(self, paths_nii):
        ram_dict_nii = {}
        for path_nii in paths_nii:
            image = nib.load(path_nii)
            if len(image.shape) != 3 or image.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE) or image.shape[2] < 2:
                raise ValueError(f"Expected 512x512 CT volume with at least two slices: {path_nii}")
            if nib.aff2axcodes(image.affine) != ('R', 'A', 'S'):
                raise ValueError(f"Expected canonical RAS CT: {path_nii}")
            ram_dict_nii[path_nii] = image
        return ram_dict_nii

    def extract_img(self, subject, target_slice):
        image = self.ram_dict_nii[str(subject['seq'])]
        neighbors = _help_extract_neighbors(image, target_slice)
        target_image = _extract_slice(image, target_slice)
        position_indices = _z_position_bin(target_slice, image.shape[2])
        return target_image, neighbors, position_indices

    def set_global_subject_idx(self, idx):
        self.global_subject_idx = idx
        subject = self.subject_boxes[self.global_subject_idx]
        image = self.ram_dict_nii[str(subject['seq'])]

        self.sample_positions = list(range(image.shape[2] - 2, -1, -1))

    def __len__(self):
        return len(self.sample_positions)

    def __getitem__(self, idx):
        ###current patient
        subject = self.subject_boxes[self.global_subject_idx]
        ### current slice
        target_slice = self.sample_positions[idx]

        target_image, neighbors, position_indices = self.extract_img(subject, target_slice)
        return target_image, neighbors, position_indices, target_slice


class RandomPairDataset(torch.utils.data.Dataset):

    def __init__(self, subject_boxes, training=False):
        super(RandomPairDataset, self).__init__()

        self.subject_boxes = subject_boxes
        self.training = training

        paths_nii = self._extract_paths(self.subject_boxes)
        self.ram_dict_nii = self._init_ram_dict(paths_nii)

    def _help_extract_img_0(self, image):
        ###random target sclice
        target_slice = random.randrange(image.shape[2] - 1)

        target_image = _extract_slice(image, target_slice)
        neighbors = _help_extract_neighbors(image, target_slice)
        position_indices = _z_position_bin(target_slice, image.shape[2])
        return target_image, neighbors, position_indices

    def _extract_img_0(self, subject):
        image = self.ram_dict_nii[str(subject['seq'])]
        target_image, neighbors, position_indices = self._help_extract_img_0(image)
        return target_image, neighbors, position_indices

    def _extract_paths(self, subject_boxes):
        paths_nii = []
        for subject in subject_boxes:
            path_nii = str(subject['seq'])
            if path_nii not in paths_nii:
                paths_nii.append(path_nii)
        return paths_nii

    def _init_ram_dict(self, paths_nii):
        ram_dict_nii = {}
        for path_nii in paths_nii:
            image = nib.load(path_nii)
            if len(image.shape) != 3 or image.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE) or image.shape[2] < 2:
                raise ValueError(f"Expected 512x512 CT volume with at least two slices: {path_nii}")
            if nib.aff2axcodes(image.affine) != ('R', 'A', 'S'):
                raise ValueError(f"Expected canonical RAS CT: {path_nii}")
            ram_dict_nii[path_nii] = image
        return ram_dict_nii

    def __len__(self):
        return len(self.subject_boxes)

    def __getitem__(self, idx):
        ### select patient
        subject = self.subject_boxes[idx]

        target_image, neighbors, position_indices = self._extract_img_0(subject)
        return target_image, neighbors, position_indices
