from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import numpy as np
import torch, os


def read_split_file(file_path):
    with open(file_path, "r", encoding="utf-8") as fp:
        return [line.strip() for line in fp if line.strip()]


class RUGDDataset(Dataset):
    def __init__(self, ids, img_dir, mask_dir, size=512, label_map=None, ignore_index=255):
        self.ids=[sample.strip() for sample in ids if sample.strip()]
        self.img_dir=img_dir
        self.mask_dir=mask_dir
        self.size=(size,size) if isinstance(size,int) else tuple(size)
        self.ignore_index=ignore_index
        self.tf=T.Compose([
            T.Resize(self.size,interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor()
        ])
        self.label_lookup=None

        if label_map is not None:
            max_label=max(label_map.keys()) if label_map else 0
            lookup=torch.full(
                (max(max_label + 1, ignore_index + 1),),
                fill_value=ignore_index,
                dtype=torch.long
            )
            for src_label,dst_label in label_map.items():
                lookup[src_label]=dst_label
            self.label_lookup=lookup

    def __len__(self):
        return len(self.ids)

    def __getitem__(self,idx):
        name=self.ids[idx].replace("\\","/")

        img=Image.open(
            os.path.join(self.img_dir,name)
        ).convert("RGB")

        mask=Image.open(
            os.path.join(self.mask_dir,name)
        )

        img=self.tf(img)

        mask=np.array(
            mask.resize(self.size,resample=Image.NEAREST),
            dtype=np.int64
        )

        mask=torch.tensor(
            mask,dtype=torch.long
        )

        if self.label_lookup is not None:
            mask=self.label_lookup[mask]

        return img,mask
