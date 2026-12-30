import copy
import torch
import tqdm
import pytorch_lightning as pl
from dataset import IMAGE_SIZE, RandomTileDataset, ValidationTileDataset
from sklearn import model_selection as sk_model_selection
from sklearn import utils as sk_utils
from lib_ext import DatasetNLST


class CTDataModule(pl.LightningDataModule):

    def __init__(self, args, image_size=IMAGE_SIZE):
        super().__init__()
        self.args = args
        self.image_size = image_size

        self.train_no_burn_in, self.train_with_burn_in, self.val_no_burn_in, self.val_with_burn_in = self.load_and_split_data()

    def load_and_split_data(self):
        if not self.args.ct_data_dir.exists():
            raise FileNotFoundError(f'provided path {self.args.ct_data_dir} does not exist')
        nlst_patient_records = DatasetNLST(data_dir=self.args.ct_data_dir).read()


        ### split in train und test/val Patienten (70/30)
        train_patients, test_and_val_patients = sk_model_selection.train_test_split(
                nlst_patient_records, test_size=0.30,random_state=self.args.seed,
        )

        ### split test/val Patienten in test und val Patienten (50/50)
        test_patients, val_patients = sk_model_selection.train_test_split(
            test_and_val_patients, test_size=0.50, random_state=self.args.seed,
        )


        ### burn ins erst später hinzugefügt
        train_no_burn_in = train_patients
        train_with_burn_in = []
        val_no_burn_in = val_patients
        val_with_burn_in = copy.deepcopy(val_patients)
        self.test_no_burn_in = test_patients

        for patient_record in val_with_burn_in:
            patient_record['force_synthetic_burn_in'] = True
            patient_record['burn_in'] = [True]

        return train_no_burn_in, train_with_burn_in, val_no_burn_in, val_with_burn_in

    def build_subject_records(self, patient_records, sample_weight):

        ### adjust patients records for training or validation
        subject_records = []

        for patient_record in tqdm.tqdm(patient_records, desc='BUILD CT BOXES'):
            force_synthetic_burn_in = patient_record.get('force_synthetic_burn_in', False)

            subject_record = {
                'ct_path': str(patient_record['path_to_nii_ct'][0]),
                'annotations': [],
                'burn_in': int(force_synthetic_burn_in),
                'force_synthetic_burn_in': force_synthetic_burn_in,
                'weight': sample_weight,
            }
            subject_records.append(subject_record)

        return subject_records

    def build_subject_dataset(self, stage):

        if stage == 'fit':
            patient_records = self.train_no_burn_in + self.train_with_burn_in ## = train_no_burn_in
            is_training = True
        elif stage == 'validate':
            patient_records = self.val_no_burn_in + self.val_with_burn_in
            is_training = False
        else:
            raise ValueError(f'Unknown stage: {stage}')

        patient_records = sk_utils.shuffle(patient_records, random_state=self.args.seed)
        subject_records = self.build_subject_records(patient_records, 1.0)

        if stage == 'fit':
            weights = self.calc_weights(subject_records=subject_records)
            subject_records, weights = sk_utils.shuffle(subject_records, weights, random_state=self.args.seed)
            dataset = RandomTileDataset(
                subject_records,
                image_size=self.image_size,
                is_training=is_training,
            )
            return {'dataset': dataset, 'weights': weights,}

        if stage == 'validate':
            dataset = ValidationTileDataset(
                subject_records,
                image_size=self.image_size,
                is_training=is_training,
            )
            return {'dataset': dataset}

    def setup(self, stage: str):
        if stage == 'fit':
            self.dataset_train = self.build_subject_dataset(stage)
            self.dataset_val = self.build_subject_dataset('validate')

    def calc_weights(self, subject_records):

        ### every weight = 1.0
        weights = []
        for subject_record in tqdm.tqdm(subject_records, desc='EXTRACT WEIGHTS'):
            weights.append(subject_record['weight'])
        return weights

    def apply_weights(self, subject_records):

        ###not used cause of WeightedRandomSampler
        weighted_subject_records = []
        for subject_record in subject_records:
            for _ in range(int(subject_record['weight'])):
                weighted_subject_records.append(copy.deepcopy(subject_record))
        return weighted_subject_records

    def train_dataloader(self):
        patches_loader = torch.utils.data.DataLoader(
            self.dataset_train['dataset'],
            shuffle=None,
            pin_memory=torch.cuda.is_available(),
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            drop_last=True,
            sampler=torch.utils.data.sampler.WeightedRandomSampler(
                weights=self.dataset_train['weights'],
                num_samples=self.args.samples_per_epoch,
                replacement=True,
            ),
        )
        return patches_loader

    def val_dataloader(self):
        patches_loader = torch.utils.data.DataLoader(
            self.dataset_val['dataset'],
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
        )
        # <MRIDataModule = CTDataModule
        return patches_loader
