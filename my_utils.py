# @brief Utils used for PyTorch training
import os
import torch
import cv2
import numpy as np
import PIL
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

def save_checkpoint(state, file_name='/output/k_cross_checkpoint.pth.tar'):
    """Save checkpoint if a new best is achieved"""
    print ("=> Saving a new best")
    torch.save(state, file_name)  # save checkpoint

def create_dir(dir_name):
    if not os.path.isdir(dir_name):
        os.makedirs(dir_name)
        
from os import makedirs
from shutil import rmtree

def make_directory(dir_path):
    if os.path.exists(dir_path):
      rmtree(dir_path)
    makedirs(dir_path)

def make_directory_exists(dir_path):
    if not os.path.exists(dir_path):
      makedirs(dir_path)
      
        
# ======================================================================================  

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder

def one_hot_encoder(data, words=True):  

    values = np.array(data)  
    d = {}
    if words:
        label_encoder = LabelEncoder()
        integer_encoded = label_encoder.fit_transform(values) 
    else:
        integer_encoded = values
    
    onehot_encoder = OneHotEncoder(sparse=False)
    integer_encoded = integer_encoded.reshape(len(integer_encoded), 1)
#     onehot_encoded = onehot_encoder.fit_transform(integer_encoded)
    
    return integer_encoded

# ======================================================================================  

from skimage.feature import local_binary_pattern

def lbp_transform(x):
    radius = 2
    n_points = 8 * radius
    METHOD = 'uniform'
    imgUMat = np.float32(x)
    gray = cv2.cvtColor(imgUMat, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, n_points, radius, METHOD)
    lbp = torch.from_numpy(lbp).float()
    return lbp