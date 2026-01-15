import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from torch.utils.data import DataLoader, SubsetRandomSampler
from sklearn.model_selection import KFold

from utils.helpers import set_seed, get_device
from data.preprocessing import create_DFCN, compute_all_subjects
from data.dataset import DataSet
from models.network import MyNetwork
from utils.metrics import test

def main():
    t1 = time.time()
    seed = 7
    set_seed(seed)
    DEVICE = get_device()

    num_window = 5
    num_regions = 90
    embed_dim = 90
    num_heads = 5
    ff_dim = 256
    k = 5
    gama = 0.01
    epoch = 300
    patiences = 60
    kk = 10

    log = open('./log-1.NC vs SMC.txt', mode='a', encoding='utf-8')

    m = loadmat('./ADNI-fMRI.mat')
    keysm = list(m.keys())
    fdata = m[keysm[3]][0:143]
    labels = m[keysm[4]][0][0:143]

    nets_all = create_DFCN(fdata, num_window)
    num_subjects = nets_all.shape[0]
    dtw_features = compute_all_subjects(nets_all, num_subjects, num_window)

    indices = np.arange(num_subjects)
    np.random.shuffle(indices)
    nets_all = nets_all[indices]
    dtw_features = dtw_features[indices]
    labels = labels[indices]

    dataset = DataSet(nets_all, dtw_features, labels)

    for bs_train in [10, 15, 20, 25]:
        for bs_test in [10, 15, 20]:
            for lr in [5e-4, 5e-5, 5e-6, 5e-7]:
                test_acc, test_auc, test_spe, test_sen, test_pre, test_recall, test_f1 = [], [], [], [], [], [], []
                label_ten, pro_ten = [], []

                KF = KFold(n_splits=kk, shuffle=True, random_state=seed)
                for fold_idx, (train_idx, test_idx) in enumerate(KF.split(dataset)):
                    train_subsampler = SubsetRandomSampler(train_idx)
                    test_subsampler = SubsetRandomSampler(test_idx)
                    datasets_train = DataLoader(dataset, batch_size=bs_train, sampler=train_subsampler)
                    datasets_test = DataLoader(dataset, batch_size=bs_test, sampler=test_subsampler)

                    model = MyNetwork(num_regions, embed_dim, num_heads, ff_dim, k, DEVICE).to(DEVICE)
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

                    min_acc = 0
                    patience = 0
                    metrics_best = {}

                    for num in range(epoch):
                        model.train()
                        train_loss, train_acc = 0, 0
                        for feature, dtw_f, label in datasets_train:
                            feature, dtw_f, label = feature.to(DEVICE), dtw_f.to(DEVICE), label.to(DEVICE)
                            feature, dtw_f = feature.float(), dtw_f.float()
                            label = label.long()

                            out = model(feature, dtw_f, k)
                            loss1 = F.nll_loss(out, label)
                            L_BNM = -torch.norm(out, 'nuc')
                            loss = loss1 + gama * L_BNM

                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()

                            train_loss += float(loss)
                            _, pred = out.max(1)
                            train_acc += int((pred == label).sum()) / feature.shape[0]

                        eval_loss, eval_acc, val_acc_epoch, spe, sen, f1, auc, pre, rec, lbs, pros = test(
                            model, datasets_test, DEVICE, k, gama)

                        if val_acc_epoch > min_acc:
                            min_acc = val_acc_epoch
                            metrics_best = {
                                'spe': spe, 'sen': sen, 'f1': f1, 'auc': auc, 
                                'pre': pre, 'rec': rec, 'lbs': lbs, 'pros': pros
                            }
                            patience = 0
                        else:
                            patience += 1
                        
                        if patience > patiences:
                            break

                    test_acc.append(min_acc)
                    test_spe.append(metrics_best['spe'])
                    test_sen.append(metrics_best['sen'])
                    test_f1.append(metrics_best['f1'])
                    test_auc.append(metrics_best['auc'])
                    test_pre.append(metrics_best['pre'])
                    test_recall.append(metrics_best['rec'])
                    label_ten.extend(metrics_best['lbs'])
                    pro_ten.extend(metrics_best['pros'])

                print(f"Average Accuracy for fold: {np.mean(test_acc)}")

    log.close()
    t3 = time.time()
    print('Total time:', (t3-t1)/60)

if __name__ == "__main__":
    main()
