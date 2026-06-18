import os
import pickle
import pandas as pd
import numpy as np
from skimage import io, transform
from skimage.color import gray2rgb
import scipy.misc as spm
import imageio
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader
import torch

class IMDBFaces(Dataset):
    def __init__(self, root_dir, csv_file, transform=None):
        self._csv_file = csv_file
        self._root_dir = root_dir
        # self._reduce_classes = reduce_classes
        self._transform = transform
        self._samples = self._extract_and_load()
    
    def __len__(self):
        return len(self._samples)
    
    def __getitem__(self, idx):
        meta = self._samples       
        path =  meta['img_path'][idx]
        age =  meta.age_label.iloc[idx]        
        # age =  np.asarray(meta.age_label.iloc[idx])
        # age =  torch.from_numpy(age)
        age =  np.array(age)
        gender =  np.asarray(meta.gender.iloc[idx])
        gender =  torch.from_numpy(gender)
        real =  meta.real.iloc[idx]
        # real =  torch.from_numpy(real)      
        ########################################
        # le = preprocessing.LabelEncoder()
        # targets = le.fit_transform(labels)
        # # targets: array([0, 1, 2, 3])
        # targets = torch.as_tensor(targets)
        # # targets: tensor([0, 1, 2, 3])
        ########################################           
        img = Image.open(self._root_dir + path)
        img = img.convert('RGB')
        if self._transform is not None:
            img = self._transform(img)            
        return {
            'faces': img,
            'ages': age,
            'real':real,
            'gender': gender
        }
    
    def _extract_and_load(self):
        meta = pd.read_csv(self._csv_file) 
        imgs_data = meta.img_path
        labels_data = meta.age_label        
        meta['real'] = meta.age
        real_age = meta.real
        gender_data = meta.gender
        # if self._reduce_classes:
        #     labels_data = meta.age.apply(self._classify_age)     
        data = pd.concat([imgs_data, labels_data, real_age, gender_data], axis=1)
        return data

    def _classify_age(self, x):
        if x < 3:return 0
        elif x >= 3 and x < 7:return 1
        elif x >= 7 and x < 15:return 2
        elif x >= 15 and x < 25:return 3
        elif x >= 25 and x < 38:return 4
        elif x >= 38 and x < 48:return 5
        elif x >= 48 and x < 60:return 6
        else:return 7

    
