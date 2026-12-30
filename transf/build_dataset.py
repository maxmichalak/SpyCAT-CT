import torch
import tqdm
import pytorch_lightning as pl
from dataset import RandomPairDataset, ValidationPairDataset
from sklearn import model_selection as sk_model_selection
from lib_ext import DatasetNLST


from sklearn import utils as sk_utils


class CTDataModule(pl.LightningDataModule):
    def __init__(self, args):
        super().__init__()
        self.args = args

        self.train_no_burn_in, self.val_no_burn_in, self.test_no_burn_in = self.load_and_split_data()

    def load_and_split_data(self):

        assert self.args.ct_data_dir.exists(), f'provided path {self.args.ct_data_dir} does not exist'

        nlst_patient_records = DatasetNLST(data_dir=self.args.ct_data_dir).read()


        ### split in train und test/val Patienten (70/30)
        train_patients, test_and_val_patients = (sk_model_selection.train_test_split(
                nlst_patient_records, test_size=0.30, random_state=self.args.seed)
        )

        ### split test/val Patienten in test und val Patienten (50/50)
        test_patients, val_patients = sk_model_selection.train_test_split(
            test_and_val_patients, test_size=0.50, random_state=self.args.seed
        )

        return train_patients, val_patients, test_patients

    def build_subject_records(self, patient_records, sample_weight, stage):


        ### adjust patients records for training or validation
        subject_records = []
        for patient_record in tqdm.tqdm(patient_records, desc='BUILD CT BOXES'):

            subject_record = {
                'seq': str(patient_record['path_to_nii_ct'][0]), ###ct path
                'seg': None, 
                'not_healthy': 0, ### = no burn in
                'weight': sample_weight,
            }
            subject_records.append(subject_record)
        return subject_records

    def build_subject_dataset(self, stage, max_2=False):
        if stage == 'fit':
            patient_records = self.train_no_burn_in
            training = True
        elif stage == 'validate':
            if max_2: ### for short validation during training, only use 2 patients
                patient_records = self.val_no_burn_in[:2]
            else:
                patient_records = self.val_no_burn_in
            training = False
        else:
            raise ValueError(f'Unknown stage: {stage}')

        if stage == 'fit':

            patient_records = sk_utils.shuffle(patient_records, random_state=self.args.seed)
            subject_records = self.build_subject_records(patient_records, 1.0, stage)
            weights = self.calc_weights(dataset_lst=subject_records)
            subject_records, weights = sk_utils.shuffle(subject_records, weights, random_state=self.args.seed)
            queue = RandomPairDataset(subject_records, training=training)

            return {'queue': queue, 'weights': weights}

        subject_records = self.build_subject_records(patient_records, 1.0, stage)
        queue = ValidationPairDataset(
            subject_records,
        )

        return {'queue': queue}

    def setup(self, stage: str):
        if stage == 'fit':
            self.dataset_train = self.build_subject_dataset(stage)
            self.dataset_val = self.build_subject_dataset('validate', max_2=True)
        if stage == 'validate':
            self.dataset_val = self.build_subject_dataset('validate')

    def calc_weights(self, dataset_lst):
        weights = []
        for data_dict in tqdm.tqdm(dataset_lst, desc='EXTRACT WEIGHTS'):
            weights.append(data_dict['weight'])
        return weights


    def train_dataloader(self):
        patches_loader = torch.utils.data.DataLoader(
            self.dataset_train['queue'],
            shuffle=None,
            pin_memory=torch.cuda.is_available(),
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            drop_last=True,
            sampler=torch.utils.data.sampler.WeightedRandomSampler(
                weights=self.dataset_train['weights'],
                num_samples=self.args.samples_per_epoch,
                replacement=True,
            )
        )
        return patches_loader

    def val_dataloader(self):
        patches_loader = torch.utils.data.DataLoader(
            self.dataset_val['queue'],
            shuffle=False,
            pin_memory=torch.cuda.is_available(),
            batch_size=self.args.batch_size_eval,
            num_workers=0,
        )
        return patches_loader
