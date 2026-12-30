import copy
from pathlib import Path


### loading datasets but not the images, only the paths and information
class SuperDataset():

    def __init__(self):
        super(SuperDataset, self).__init__()

    def get_template_dict(self):
        template_dict = {
            "t1": [],
            "t1ks": [],
            "t2": [],
            "swi": [],
            "flair": [],
            "ct": [],
            "xray": [],
            "etc": [],
            "seg": [],
            "not_healthy": [],
            "class_label": [],
            "cdr": [],
            "mask": [],
            "keyword": [],
        }
        return template_dict


class DatasetNLST(SuperDataset):

    def __init__(self, data_dir):
        super(DatasetNLST, self).__init__()
        self.file_cat = "NLST"
        self.data_dir = Path(data_dir)

    def read(self):
        template_dict = super().get_template_dict()
        lst_template_dict = []

        lst_files_ct = sorted(self.data_dir.rglob("*_CT_preproc.nii.gz"))

        for ct in lst_files_ct:
            data_dict = copy.deepcopy(template_dict)
            data_dict["path_to_nii_ct"] = [str(ct)]
            data_dict["not_healthy"] = [False]
            data_dict["annotations"] = []
            data_dict["keyword"] = ["nlst"]

            lst_template_dict.append(data_dict)
        return lst_template_dict

