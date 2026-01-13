# code adapted from the code of https://arxiv.org/abs/1907.02392
import torch.optim
import numpy as np
import network
import data_biexp
import time
from os.path import join
import os
from shutil import copyfile
import argparse
import csv
import json


def write_csv(log_rows, epoch, time, tloss, vloss, LR):
    headers = ["Epoch", "Time",  "train loss", "val loss", "LR"]
    log_rows.append((epoch + 1,
                 "{:.5f}".format(time), "{:.5f}".format(tloss),
                 "{:.5f}".format(vloss), LR))
    with open(f'{save_dir}/log.csv', 'w') as metrics_file:
        f_csv = csv.writer(metrics_file)
        f_csv.writerow(headers)
        f_csv.writerows(log_rows)


if __name__ == '__main__':
    project_dir = os.getcwd()
    start_run_at = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    save_dir = join(project_dir, 'experiments/%s' % start_run_at)
    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)
    copyfile(project_dir + '/train_biexponential.py', save_dir + '/train_biexponential.py')
    copyfile(project_dir + '/network.py', save_dir + '/network.py')
    copyfile(project_dir + '/data_biexp.py', save_dir + '/data_biexp.py')

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='FCNN', help='Choose which model to train')
    parser.add_argument("--self_supervised", action='store_true', default=False, help="If set, use self-supervised learning.")
    parser.add_argument('--loss', type=str, default="l2",
                        help='Choose which loss function to use', choices=["l2",
                                                                           "rbias2+rvar"])
    parser.add_argument('--bias_weight', type=float, default=0.9,
                        help='The weighting parameter of the bias term in bias+sd loss')
    parser.add_argument('--top_k', type=float, default=1,
                        help='Only optimize for the top k of parameters with the most bias')
    parser.add_argument('--weight_decay', type=float, default=0,
                        help='The weight decay parameter',
                        choices=[0, 1e-5])
    parser.add_argument('--SNR_min', type=int, default=40,
                        help='Lower bound of signal-to-noise ratio (assume signal = 1)')
    parser.add_argument('--SNR_max', type=int, default=80,
                        help='Upper bound of signal-to-noise ratio (assume signal = 1)')
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='Batch size of training')
    parser.add_argument('--hidden_size', type=int, default=1024,
                        help='hidden size of network')
    parser.add_argument('--early_stop_patience', type=int, default=10,
                        help='The number of epochs to wait before early stop')
    parser.add_argument('--ReduceLROnPlateau_patience', type=int, default=5,
                        help='The number of epochs to wait before reduce learning rate')


    args = parser.parse_args()
    with open(save_dir + "/arguments.txt", "w") as f:
        json.dump(args.__dict__, f, indent=2)

    if args.model == "FCNN":
        neural_network = network.fcnn(input_size=12, hidden_size=args.hidden_size)
    neural_network.cuda()
    optimizer = torch.optim.Adam(neural_network.parameters(), lr=1e-4, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min',
                                                           patience=args.ReduceLROnPlateau_patience, factor=0.5)
    N_epoch_max = 10000
    early_stop_patience = args.early_stop_patience
    t_start = time.time()
    nll_mean = []
    if args.loss == "rbias2+rvar":
        bias_weight = args.bias_weight
        n_realization = 100
        train_loader, (val_parameter_gt, val_s_t) = data_biexp.load_dict(folder="20250904",
                                                                   SNR=[np.inf, np.inf],
                                                                   batch_size=args.batch_size)
        AddGaussianNoise = data_biexp.AddGaussianNoise(1, [args.SNR_min, args.SNR_max])
    else:
        train_loader, (val_parameter_gt, val_s_t) = data_biexp.load_dict(folder="20250904",
                                                                   SNR=[args.SNR_min, args.SNR_max],
                                                                   batch_size=args.batch_size)
    max_d0_vs_kappa = torch.tensor([0.95, 1.2, 3.0]).to(val_parameter_gt)
    val_parameter_gt = val_parameter_gt / max_d0_vs_kappa.view(1, 3)

    print('Epoch \tTime \tNLL train\tNLL val\tLR')
    nll_mean_val_min = 1e10
    log_rows = []
    for epoch in range(N_epoch_max):
        for i, (x, l) in enumerate(train_loader):
            x = x / max_d0_vs_kappa.view(1, 3)
            if args.model == "FCNN":
                l = l.to(torch.float32)
                x_hat = neural_network(l)
            x_hat = torch.clamp(x_hat, min=0, max=1)
            if args.loss == "l2":
                nll = torch.nn.MSELoss()(x_hat, x)
            elif args.loss == "rbias2+rvar":
                input_signal = AddGaussianNoise(l.unsqueeze(0).repeat(n_realization, 1, 1))
                x_hat = neural_network(input_signal.reshape(-1, l.shape[1])).reshape(n_realization, l.shape[0], x.shape[1])  # (n_noise_realization, batch_size, n_parameter)
                x_hat = torch.clamp(x_hat, min=0, max=1)
                bias = torch.mean(x_hat, dim=0) - x
                sd = torch.std(x_hat, dim=0)
                nll = torch.mean(torch.square(bias / x)) * bias_weight + torch.mean(torch.square(sd / x)) * (
                            1 - bias_weight)
            nll.backward()
            nll_mean.append(nll.item())
            optimizer.step()
            optimizer.zero_grad()
        neural_network.eval()
        with torch.no_grad():
            x_hat = torch.zeros_like(val_parameter_gt)
            for i in range(0, val_parameter_gt.shape[0], args.batch_size):
                if args.model == "FCNN":
                    x_hat[i:i + args.batch_size] = neural_network(val_s_t[i:i + args.batch_size])
            x_hat = torch.clamp(x_hat, min=0, max=1)
            if args.loss == "l2":
                nll_val = torch.nn.MSELoss()(x_hat, val_parameter_gt)
            elif args.loss == "rbias2+rvar":
                _val_s_t = AddGaussianNoise(val_s_t.unsqueeze(0).repeat(n_realization, 1, 1))
                x_hat = torch.zeros(n_realization * val_parameter_gt.shape[0], val_parameter_gt.shape[1]).to(val_parameter_gt)
                for i in range(0, x_hat.shape[0], args.batch_size * n_realization):
                    x_hat[i:i + args.batch_size * n_realization] = neural_network(_val_s_t.reshape(-1, val_s_t.shape[1])[i:i + args.batch_size * n_realization])
                x_hat = x_hat.reshape(n_realization, val_parameter_gt.shape[0], val_parameter_gt.shape[1])  # (n_noise_realization, val_size, n_parameter)
                x_hat = torch.clamp(x_hat, min=0, max=1)
                bias = torch.mean(x_hat, dim=0) - val_parameter_gt
                sd = torch.std(x_hat, dim=0)
                nll_val = torch.mean(torch.square(bias / val_parameter_gt)) * bias_weight \
                      + torch.mean(torch.square(sd / val_parameter_gt)) * (1 - bias_weight)
        print('%.3i \t%.2f \t%.6f\t%.6f\t%.2e' % (epoch + 1,
                                                  (time.time() - t_start)/60.,
                                                  np.mean(nll_mean),
                                                  nll_val.item(),
                                                  optimizer.param_groups[0]['lr'],
                                                  ), flush=True)
        write_csv(log_rows, epoch + 1, (time.time() - t_start) / 60., np.mean(nll_mean),
                  nll_val.item(), optimizer.param_groups[0]['lr'])
        if nll_val.item() < nll_mean_val_min:
            inpatience = 0
            nll_mean_val_min = nll_val.item()
            torch.save(neural_network.state_dict(), f"{save_dir}/{args.model}_epoch_{epoch+1}.pt")
        else:
            inpatience += 1
            if inpatience == early_stop_patience:
                break
        scheduler.step(nll_val.item())
        nll_mean = []
        neural_network.train()