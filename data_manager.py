import glob
import cv2
import random
import numpy as np
import pickle
import os

from torch.utils import data
import torch


class TrainDataset(data.Dataset):

    def __init__(self, config):
        super().__init__()
        self.config = config

        train_list_file = os.path.join(config.datasets_dir, config.train_list)
        if not os.path.exists(train_list_file) or os.path.getsize(train_list_file) == 0:
            files = os.listdir(os.path.join(config.datasets_dir, 'ground_truth'))
            random.shuffle(files)
            n_train = int(config.train_size * len(files))
            train_list = files[:n_train]
            test_list = files[n_train:]
            np.savetxt(os.path.join(config.datasets_dir, config.train_list), np.array(train_list), fmt='%s')
            np.savetxt(os.path.join(config.datasets_dir, config.test_list), np.array(test_list), fmt='%s')

        self.imlist = np.loadtxt(train_list_file, str)

    def __getitem__(self, index):
        
        t = cv2.imread(os.path.join(self.config.datasets_dir, 'ground_truth', str(self.imlist[index])), 1).astype(np.float32)
        x = cv2.imread(os.path.join(self.config.datasets_dir, 'cloudy_image', str(self.imlist[index])), 1).astype(np.float32)

        M = np.clip((t-x).sum(axis=2), 0, 1).astype(np.float32)
        x = x / 255.0
        t = t / 255.0
        
        x = x.transpose(2, 0, 1)
        t = t.transpose(2, 0, 1)

        # Duplicate channel 0 as a placeholder NIR band to make it 4 channels
        x = np.concatenate([x, x[0:1, :, :]], axis=0)
        t = np.concatenate([t, t[0:1, :, :]], axis=0)

        # Dummy SAR data (2 bands)
        sar = np.zeros((2, x.shape[1], x.shape[2]), dtype=np.float32)

        return {
            'input': torch.from_numpy(x).float(),
            'target': torch.from_numpy(t).float(),
            'sar': torch.from_numpy(sar).float(),
            'mask': torch.from_numpy(M).float()
        }

    def __len__(self):
        return len(self.imlist)


class TestDataset(data.Dataset):
    def __init__(self, test_dir, in_ch, out_ch):
        super().__init__()
        self.test_dir = test_dir
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.test_files = os.listdir(os.path.join(test_dir, 'cloudy_image'))

    def __getitem__(self, index):
        filename = os.path.basename(self.test_files[index])
        
        x = cv2.imread(os.path.join(self.test_dir, 'cloudy_image', filename), 1).astype(np.float32)
        x = x / 255.0
        x = x.transpose(2, 0, 1)
        
        # Duplicate channel 0 as a placeholder NIR band to make it 4 channels
        x = np.concatenate([x, x[0:1, :, :]], axis=0)
        
        # Dummy SAR data (2 bands)
        sar = np.zeros((2, x.shape[1], x.shape[2]), dtype=np.float32)

        return {
            'input': torch.from_numpy(x).float(),
            'sar': torch.from_numpy(sar).float(),
            'filename': filename
        }

    def __len__(self):
        return len(self.test_files)
