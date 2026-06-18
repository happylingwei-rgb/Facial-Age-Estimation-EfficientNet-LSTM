import os
import pickle
import pandas as pd
import numpy as np
import torch
from skimage import io, transform
from skimage.color import gray2rgb
import scipy.misc as spm
import imageio
from PIL import Image, ImageOps
from torch.utils.data import Dataset, DataLoader

class IMDBFaces(Dataset):

    def __init__(self, root_dir, csv_file, reduce_classes, transform=None):
        self._csv_file = csv_file
        self._root_dir = root_dir
        self._reduce_classes = reduce_classes
        self._transform = transform
        self._samples = self._extract_and_load()
    
    def __len__(self):
        return len(self._samples)

    
    def __getitem__(self, idx):
#         root_dir = data_dir
        meta = self._samples
        
        path =  meta['path'][idx]
        age =  meta.age.iloc[idx]
        real =  np.asarray(meta.real.iloc[idx])
        real =  torch.from_numpy(real)
        
        
        
        img = Image.open(self._root_dir + path)
        img = img.convert('RGB')
        
#         img = np.uint8(transform.resize(
#             imageio.imread(path, as_gray=True),
#                 (224, 224)
#         ) * 255)
#         # Convert to 3d, as model expects 3d.
#         img = np.asarray([img, img, img])
#         img = gray2rgb(img)

        if self._transform is not None:
            img = self._transform(img)
            
        return {
            'faces': img,
            'ages': age,
            'real':real
        }
    
    def _extract_and_load(self):
        meta = pd.read_csv(self._csv_file) 
        imgs_data = meta.path
        meta['real'] = meta.age
        real_age = meta.real
        if self._reduce_classes:
            labels_data = meta.age.apply(self._classify_age)
        
        data = pd.concat([imgs_data, labels_data, real_age], axis=1)
        return data
    
    def _classify_age(self, x):
        if x < 3:return 0
        elif x >= 3 and x < 7:return 1
        elif x >= 7 and x < 15:return 2
        elif x >= 15 and x < 25:return 3
        elif x >= 25 and x < 38:return 4
        elif x >= 38 and x < 48:return 5
        elif x >= 48 and x < 60:return 6
        # elif x >= 54 and x < 60:return 7
        else:return 7

    # def _classify_age(self, x):
    #     if x < 3:
    #         return 0
    #     elif x >= 3 and x < 7:
    #         return 1
    #     elif x >= 7 and x < 14:
    #         return 2
    #     elif x >= 14 and x < 21:
    #         return 3
    #     elif x >= 21 and x < 31:
    #         return 4
    #     elif x >= 31 and x < 41:
    #         return 5
    #     elif x >= 41 and x < 51:
    #         return 6
    #     elif x >= 51 and x < 65:
    #         return 7
    #     elif x >= 65 and x < 81:
    #         return 8
    #     else:
    #         return 9