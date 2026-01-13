import numpy as np
import torch
from scipy.optimize import curve_fit
from tqdm import trange
import time
from os.path import join
import os
from shutil import copyfile
import scipy.integrate as integrate
import network


def simulate_DW(D0_array, VS_array, kappa_array, t_b_array, sigma, N_realization):
    N_D0, N_VS, N_kappa, N_t_b = D0_array.shape[0], VS_array.shape[0], kappa_array.shape[0], t_b_array.shape[0]
    S0 = 1
    S_array = np.zeros((N_D0, N_VS, N_kappa, N_realization, N_t_b))
    np.random.seed(666)
    for i in trange(N_D0, desc="D0 simulation", position=0, leave=False, colour='green', ncols=80):
        for j in range(N_VS):
            for k in range(N_kappa):
                D0 = D0_array[i]
                VS = VS_array[j]
                kappa = kappa_array[k]
                d = 3
                I = D0 / 2 / kappa
                zeta = 1 / VS * I / d
                alpha = 1 + zeta
                tau = I ** 2 / D0
                t = t_b_array[:, 0]
                A = 2 * (np.sqrt(alpha) - 1) / alpha ** 2
                B = 2 * (np.sqrt(alpha) - 1) * (np.sqrt(alpha) - 2) / alpha ** 3
                C = (8 * (np.sqrt(alpha) - 1) ** 2 - zeta * np.sqrt(alpha)) / alpha ** 4

                def f(y, t, zeta, A, C):
                    return (A * np.sqrt(y) + C * y ** (3 / 2) +
                            np.imag(1 / (1 + zeta + 2 * 1j * np.sqrt(y) * (1j * np.sqrt(y) - 1) *
                                         (1 - np.sqrt(1 + zeta / (1j * np.sqrt(y) - 1) ** 2))))) * \
                        np.exp(-t * y) / y ** 2

                def f_int(t, zeta, A, C):
                    return integrate.quad(f, 0, np.inf, args=(t, zeta, A, C))[0]
                vec_f_int = np.vectorize(f_int)
                t_unique, indices = np.unique(t, return_inverse=True)
                Dt_array = D0 * (vec_f_int(t_unique / tau, zeta, A, C)[indices] / (np.pi * t / tau) + \
                           1 / alpha + 2 * A / np.sqrt(np.pi * t / tau) + B / (t / tau) - C * (t / tau) ** (-3 / 2) / np.sqrt(np.pi))
                if np.all(Dt_array > 0) and np.all(Dt_array < D0):
                    S = np.zeros(N_t_b)
                    for i_t_b in range(N_t_b):
                        S[i_t_b] = S0 * np.exp(-t_b_array[i_t_b, 1] * Dt_array[i_t_b])
                else:
                    S = np.nan
                for l in range(N_realization):
                    S_array[i, j, k, l, :] = np.abs(S + np.random.normal(0, sigma, N_t_b) + 1j * np.random.normal(0, sigma, N_t_b))
    return Dt_array, S_array


def simulate_DW_biexp(fs_array, Ds_array, Df_array, b_array, sigma, N_realization):
    N_fs, N_Ds, N_Df, N_b = fs_array.shape[0], Ds_array.shape[0], Df_array.shape[0], b_array.shape[0]
    S_array = np.zeros((N_fs, N_Ds, N_Df, N_realization, N_b))
    np.random.seed(666)
    for i in trange(N_fs, desc="f simulation", position=0, leave=False, colour='green', ncols=80):
        for j in range(N_Ds):
            for k in range(N_Df):
                fs = fs_array[i]
                Ds = Ds_array[j]
                Df = Df_array[k]
                if Ds > Df:
                    S = np.nan
                else:
                    S = fs * np.exp(-b_array * Ds) + (1 - fs) * np.exp(-b_array * Df)
                for l in range(N_realization):
                    S_array[i, j, k, l, :] = np.abs(S + np.random.normal(0, sigma, N_b) + 1j * np.random.normal(0, sigma, N_b))
    return S_array


def fit_rwbm_simulation_nllsq(simulated_DW_data, t_b_array, bounds):
    N_D0, N_VS, N_kappa, N_realization, _ = simulated_DW_data.shape
    p_hat = np.zeros_like(simulated_DW_data[..., :3])
    for n_D0 in trange(N_D0, desc="D0 nllsq", position=0, leave=False, colour='green', ncols=80):
        for n_VS in range(N_VS):
            for n_kappa in range(N_kappa):
                for n_realization in range(N_realization):
                    fitting_result = fit_rwbm_voxel_nllsq(
                        simulated_DW_data[n_D0, n_VS, n_kappa, n_realization, :],
                        t_b_array,
                        bounds)
                    if np.isnan(np.sum(fitting_result)):
                        p_hat[n_D0, n_VS, n_kappa, n_realization, :] = fitting_result
                    else:
                        p_hat[n_D0, n_VS, n_kappa, n_realization, :] = fitting_result[:3]
    D0 = p_hat[..., 0]  # um^2/ms
    VS = p_hat[..., 1]
    kappa = p_hat[..., 2]
    return D0, VS, kappa


def fit_biexp_simulation_nllsq(simulated_DW_data, b_array, bounds):
    N_fs, N_Ds, N_Df, N_realization, _ = simulated_DW_data.shape
    p_hat = np.zeros_like(simulated_DW_data[..., :3])
    for n_fs in trange(N_fs, desc="fs nllsq", position=0, leave=False, colour='green', ncols=80):
        for n_Ds in range(N_Ds):
            for n_Df in range(N_Df):
                for n_realization in range(N_realization):
                    fitting_result = fit_biexp_voxel_nllsq(
                        simulated_DW_data[n_fs, n_Ds, n_Df, n_realization, :],
                        b_array,
                        bounds)
                    if np.isnan(np.sum(fitting_result)):
                        p_hat[n_fs, n_Ds, n_Df, n_realization, :] = fitting_result
                    else:
                        p_hat[n_fs, n_Ds, n_Df, n_realization, :] = fitting_result[:3]
    fs = p_hat[..., 0]  # um^2/ms
    Ds = p_hat[..., 1]
    Df = p_hat[..., 2]
    return fs, Ds, Df


def full_RWBM(X, D0, VS, kappa):
    t, b = X
    S0 = 1
    d = 3
    I = D0 / 2 / kappa
    zeta = 1 / VS * I / d
    alpha = 1 + zeta
    tau = I ** 2 / D0
    A = 2 * (np.sqrt(alpha) - 1) / alpha ** 2
    B = 2 * (np.sqrt(alpha) - 1) * (np.sqrt(alpha) - 2) / alpha ** 3
    C = (8 * (np.sqrt(alpha) - 1) ** 2 - zeta * np.sqrt(alpha)) / alpha ** 4

    def f(y, t, zeta, A, C):
        return (A * np.sqrt(y) + C * y ** (3 / 2) +
                np.imag(1 / (1 + zeta + 2 * 1j * np.sqrt(y) * (1j * np.sqrt(y) - 1) *
                             (1 - np.sqrt(1 + zeta / (1j * np.sqrt(y) - 1) ** 2))))) * \
            np.exp(-t * y) / y ** 2

    def f_int(t, zeta, A, C):
        return integrate.quad(f, 0, np.inf, args=(t, zeta, A, C))[0]

    vec_f_int = np.vectorize(f_int)
    t_unique, indices = np.unique(t, return_inverse=True)
    Dt_array = D0 * (vec_f_int(t_unique / tau, zeta, A, C)[indices] / (np.pi * t / tau) + \
                     1 / alpha + 2 * A / np.sqrt(np.pi * t / tau) + B / (t / tau) - C * (t / tau) ** (
                             -3 / 2) / np.sqrt(np.pi))
    S = S0 * np.exp(-b * Dt_array)
    return S


def biexp(b, fs, Ds, Df):
    S = fs * np.exp(-b * Ds) + (1 - fs) * np.exp(-b * Df)
    return S



def fit_rwbm_voxel_nllsq(DW_signal_across_t_b, t_b_array, bounds, p0=None):
    func = full_RWBM
    try:
        if bounds is not None:
            p_hat = curve_fit(func,
                              (t_b_array[:, 0], t_b_array[:, 1]),
                              DW_signal_across_t_b,
                              bounds=bounds,
                              p0=p0)[0]
        else:
            p_hat = curve_fit(func,
                              (t_b_array[:, 0], t_b_array[:, 1]),
                              DW_signal_across_t_b)[0]
    except ValueError:
        p_hat = np.nan
    except RuntimeError:
        p_hat = np.nan
    return p_hat


def fit_biexp_voxel_nllsq(DW_signal_across_b, b_array, bounds):
    func = biexp
    try:
        p_hat = curve_fit(func,
                          b_array,
                          DW_signal_across_b,
                          bounds=bounds)[0]
    except ValueError:
        p_hat = np.nan
    except RuntimeError:
        p_hat = np.nan
    return p_hat


def get_max_suffix_file(directory):
    max_num = -1
    max_file = None
    for filename in os.listdir(directory):
        # Check if the filename starts with "a_" and ends with ".pt"
        if filename.startswith("FCNN_epoch_") and filename.endswith(".pt"):
            # Extract the numeric part between "a_" and ".pt"
            number_part = filename[len("FCNN_epoch_"):-len(".pt")]
            try:
                num = int(number_part)
            except ValueError:
                # If conversion fails, skip this file
                continue
            if num > max_num:
                max_num = num
                max_file = os.path.join(directory, filename)
    return max_file


def fit_rwbm_network(model, model_id, DW_signal_across_t_b):
    if model == "FCNN":
        neural_network = network.fcnn(hidden_size=1024)
    neural_network.cuda()
    if model == "FCNN":
        state_dict = {k: v for k, v in torch.load(get_max_suffix_file(project_dir + '/experiments/' + model_id)).items() if
                      'tmp_var' not in k}
    neural_network.load_state_dict(state_dict)
    neural_network.eval()
    DW_signal_across_t_b_shape = DW_signal_across_t_b.shape
    DW_signal_across_t_b = DW_signal_across_t_b.reshape(-1, 18)
    if model == "FCNN":
        DW_signal_across_t_b = torch.from_numpy(DW_signal_across_t_b).to(torch.float32).cuda()
    with torch.no_grad():
        p_hat = neural_network(DW_signal_across_t_b)
    p_hat = torch.clamp(p_hat, min=0, max=1)
    max_d0_vs_kappa = torch.tensor([3.3, 5, 0.1]).to(p_hat)
    p_hat = p_hat * max_d0_vs_kappa.view(1, 3)
    p_hat = p_hat.cpu().numpy().reshape(DW_signal_across_t_b_shape[:-1] + (3,))
    D0 = p_hat[..., 0]  # um^2/ms
    VS = p_hat[..., 1]
    kappa = p_hat[..., 2]
    return D0, VS, kappa


def fit_biexp_network(model, model_id, DW_signal_across_t_b):
    if model == "FCNN":
        neural_network = network.fcnn(hidden_size=1024, input_size=12)
    neural_network.cuda()
    if model == "FCNN":
        state_dict = {k: v for k, v in torch.load(get_max_suffix_file(project_dir + '/experiments/' + model_id)).items() if
                      'tmp_var' not in k}
    neural_network.load_state_dict(state_dict)
    neural_network.eval()
    DW_signal_across_t_b_shape = DW_signal_across_t_b.shape
    DW_signal_across_t_b = DW_signal_across_t_b.reshape(-1, 12)
    if model == "FCNN":
        DW_signal_across_t_b = torch.from_numpy(DW_signal_across_t_b).to(torch.float32).cuda()
    with torch.no_grad():
        p_hat = neural_network(DW_signal_across_t_b)
    p_hat = torch.clamp(p_hat, min=0, max=1)
    max_fs_Ds_Df = torch.tensor([0.95, 1.2, 3.0]).to(p_hat)
    p_hat = p_hat * max_fs_Ds_Df.view(1, 3)
    p_hat = p_hat.cpu().numpy().reshape(DW_signal_across_t_b_shape[:-1] + (3,))
    fs = p_hat[..., 0]  # um^2/ms
    Ds = p_hat[..., 1]
    Df = p_hat[..., 2]
    return fs, Ds, Df



def simulation_study(method,
                     save=True,
                     N_realization=50,
                     sigma=0.1,
                     D0_array=np.arange(1, 3.3, 2.3 / 50),
                     VS_array=np.arange(0.5, 5, (5 - 0.5) / 50),
                     kappa_array=np.arange(1e-3, 0.1, (0.1 - 1e-3) / 50),
                     experiment_dir=None):
    t_b_array = np.stack((np.array([34.7] * 5 + [19.0] * 4 + [13.3] * 4 + [56.3] * 5),
                          np.array([50, 300, 500, 750, 900,
                                    50, 300, 600, 900,
                                    50, 100, 200, 320,
                                    50, 300, 500, 750, 1000]) / 1000),
                         axis=1)
    _, simulated_DW_data = simulate_DW(D0_array=D0_array,   # um^2/ms
                                    VS_array=VS_array,   # um
                                    kappa_array=kappa_array,   # um/ms
                                    t_b_array=t_b_array,
                                    sigma=sigma,
                                    N_realization=N_realization)

    if method == 'nllsq-trf':
        D0_hat, VS_hat, kappa_hat = fit_rwbm_simulation_nllsq(simulated_DW_data, t_b_array,
                                                                  bounds=(1e-4, [3.3, 5., 0.1]))
    elif method == 'fcnn':
        D0_hat, VS_hat, kappa_hat = fit_rwbm_network('FCNN', "20250323_132506",
                                                  simulated_DW_data)  #  B2V-Net with lambda = 0.9 as an example

    if save:
        np.save(experiment_dir + "/D0_array.npy", D0_array)
        np.save(experiment_dir + "/VS_array.npy", VS_array)
        np.save(experiment_dir + "/kappa_array.npy", kappa_array)
        np.save(experiment_dir + "/t_b_array.npy", t_b_array)
        np.save(experiment_dir + "/D0_hat.npy", D0_hat)
        np.save(experiment_dir + "/VS_hat.npy", VS_hat)
        np.save(experiment_dir + "/kappa_hat.npy", kappa_hat)


def simulation_study_biexp(method,
                     save=True,
                     N_realization=50,
                     sigma=0.1,
                     fs_array=np.arange(1, 3.3, 2.3 / 50),
                     Ds_array=np.arange(0.5, 5, (5 - 0.5) / 50),
                     Df_array=np.arange(1e-3, 0.1, (0.1 - 1e-3) / 50),
                     experiment_dir=None):
    b_array = np.array([0, 50, 80, 100, 150, 200, 300, 500, 800, 1000, 1300, 1700]) / 1000
    simulated_DW_data = simulate_DW_biexp(fs_array=fs_array,   # um^2/ms
                                    Ds_array=Ds_array,   # um
                                    Df_array=Df_array,   # um/ms
                                    b_array=b_array,
                                    sigma=sigma,
                                    N_realization=N_realization)
    if method == 'nllsq-trf':
        fs_hat, Ds_hat, Df_hat = fit_biexp_simulation_nllsq(simulated_DW_data,
                                                            b_array,
                                                            bounds=([0.4, 0.3, 1.2], [0.95, 1.2, 3.0]))
    elif method == 'fcnn':
        fs_hat, Ds_hat, Df_hat = fit_biexp_network('FCNN', "20250904_173237",
                                                  simulated_DW_data)  #  B2V-Net with lambda = 0.9 as an example

    if save:
        np.save(experiment_dir + "/fs_array.npy", fs_array)
        np.save(experiment_dir + "/Ds_array.npy", Ds_array)
        np.save(experiment_dir + "/Df_array.npy", Df_array)
        np.save(experiment_dir + "/b_array.npy", b_array)
        np.save(experiment_dir + "/fs_hat.npy", fs_hat)
        np.save(experiment_dir + "/Ds_hat.npy", Ds_hat)
        np.save(experiment_dir + "/Df_hat.npy", Df_hat)


def create_experiment_dir(project_dir):
    start_run_at = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    experiment_dir = join(project_dir, 'experiments/%s' % start_run_at)
    if not os.path.isdir(experiment_dir):
        os.makedirs(experiment_dir)
    return experiment_dir


def save_code(project_dir, experiment_dir, file_name):
    copyfile(project_dir + file_name, experiment_dir + file_name)
    return


if __name__ == '__main__':
    project_dir = os.getcwd()
    experiment_dir = create_experiment_dir(project_dir=project_dir)
    save_code(project_dir=project_dir, experiment_dir=experiment_dir, file_name='/main.py')

    simulation_study(method='nllsq-trf',  # 'nllsq-trf' or 'fcnn'
                     D0_array=np.linspace(1.35, 3.3, num=10) + (3.3 - 1.35)/99/2,
                     VS_array=np.linspace(1.2, 5, num=10) + (5 - 1.2)/99/2,
                     kappa_array=np.linspace(0.03, 0.1, num=10) + (0.1 - 0.03)/99/2,
                     sigma=1/50, N_realization=100, save=True, experiment_dir=experiment_dir)

    # simulation_study_biexp(method='fcnn',  # 'nllsq-trf' or 'fcnn'
    #                        fs_array=np.linspace(0.4, 0.95, num=10) + (0.95 - 0.4)/99/2,
    #                        Ds_array=np.linspace(0.3, 1.2, num=10) + (1.2 - 0.3)/99/2,
    #                        Df_array=np.linspace(1.2, 3.0, num=10) + (3.0 - 1.2)/99/2,
    #                        sigma=1/60, N_realization=100, save=True, experiment_dir=experiment_dir)



