import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os


class AddGaussianNoise(object):
    def __init__(self, signal_magnitude, SNR):
        assert len(SNR) == 2, "Please supply the upper and lower bound of the SNR, which should be a list of length 2"
        assert SNR[1] >= SNR[0], "The upper bound of the SNR should be equal or higher than the lower bound"
        self.signal_magnitude = signal_magnitude
        self.SNR = SNR

    def __call__(self, tensor):
        if self.SNR[0] == np.inf:
            SNR_instance = np.array([np.inf])
        else:
            SNR_instance = np.random.rand(1) * (self.SNR[1] - self.SNR[0]) + self.SNR[0]
        noise_std = self.signal_magnitude / SNR_instance
        noise_std = torch.from_numpy(noise_std).to(tensor)
        return torch.abs(tensor + torch.randn(tensor.size(), device=tensor.device) * noise_std + \
            1j * torch.randn(tensor.size(), device=tensor.device) * noise_std)

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1})'.format(self.mean, self.std)


class CustomImageDataset(Dataset):
    def __init__(self, p, s, transform=None, target_transform=None):
        self.s = s
        self.p = p
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.p)

    def __getitem__(self, idx):
        s = self.s[idx]
        p = self.p[idx]
        if self.transform:
            p = self.transform(p)
        if self.target_transform:
            s = self.target_transform(s)
        return p, s


def load_dict(folder, SNR=[50, 50], batch_size=64):
    project_dir = os.getcwd()
    train_val_d0_gt = np.load(f"{project_dir}/data/simulation/{folder}/D0.npy")
    train_val_vs_gt = np.load(f"{project_dir}/data/simulation/{folder}/VS.npy")
    train_val_kappa_gt = np.load(f"{project_dir}/data/simulation/{folder}/kappa.npy")
    train_val_s_t_gt = np.load(f"{project_dir}/data/simulation/{folder}/st.npy")

    xv, yv, zv = np.meshgrid(train_val_d0_gt, train_val_vs_gt, train_val_kappa_gt, indexing='ij')
    train_val_parameter_gt = np.stack((xv, yv, zv), axis=3)
    train_val_parameter_gt = train_val_parameter_gt.reshape(-1, 3)
    train_val_s_t_gt = train_val_s_t_gt.reshape(-1, 18)

    n_entry_train = train_val_s_t_gt.shape[0]
    index = np.arange(n_entry_train)
    np.random.seed(666)
    index = np.random.permutation(index)
    train_val_s_t_gt = np.concatenate([train_val_s_t_gt[i:i + 1] for i in index], 0)
    train_val_parameter_gt = np.concatenate([train_val_parameter_gt[i:i + 1] for i in index], 0)

    train_val_parameter_gt = train_val_parameter_gt.astype(np.float32)

    train_percent = 0.8

    training_data = CustomImageDataset(torch.from_numpy(train_val_parameter_gt[:int(train_percent * n_entry_train)]).cuda(),
                                       torch.from_numpy(train_val_s_t_gt[:int(train_percent * n_entry_train)]).cuda(),
                                       target_transform=AddGaussianNoise(1, SNR))

    train_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True)

    val_parameter_gt = train_val_parameter_gt[int(train_percent * n_entry_train):]
    val_s_t_gt = train_val_s_t_gt[int(train_percent * n_entry_train):]
    np.random.seed(666)

    assert len(SNR) == 2, "Please supply the upper and lower bound of the SNR, which should be a list of length 2"
    assert SNR[1] >= SNR[0], "The upper bound of the SNR should be equal or higher than the lower bound"
    if SNR[0] == np.inf:
        SNR_instance = np.array([np.inf])
    else:
        SNR_instance = np.random.rand(val_parameter_gt.shape[0]) * (SNR[1] - SNR[0]) + SNR[0]
    noise_std = 1 / SNR_instance

    val_s_t = val_s_t_gt + noise_std[..., np.newaxis] * np.random.randn(*val_s_t_gt.shape) + \
              1j * noise_std[..., np.newaxis] * np.random.randn(*val_s_t_gt.shape)
    val_s_t = np.abs(val_s_t)

    return train_loader, \
        (torch.from_numpy(val_parameter_gt).cuda(),
         torch.from_numpy(val_s_t.astype(np.float32)).cuda())

