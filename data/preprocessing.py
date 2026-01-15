import numpy as np
from fastdtw import fastdtw
from joblib import Parallel, delayed
from utils.helpers import euclidean_distance

def create_DFCN(dataset, num_window):
    win_length = dataset.shape[2] // num_window
    nets_all = []
    for i in range(dataset.shape[0]):
        nets = []
        datas = dataset[i]
        for j in range(num_window):
            window = datas[:, win_length * j:win_length * (j + 1)]
            nets.append(window)
        nets_all.append(nets)
    nets_all = np.array(nets_all)
    return nets_all

def compute_dtw_for_subject(subject_data, num_time_windows):
    dtw_distances = np.zeros((90, 10))
    for region_idx in range(90):
        time_windows = subject_data[:, region_idx, :]
        distances = []
        for i in range(num_time_windows):
            for j in range(i + 1, num_time_windows):
                time_series_i = time_windows[i]
                time_series_j = time_windows[j]
                dist, _ = fastdtw(time_series_i, time_series_j, dist=euclidean_distance)                
                distances.append(dist)
        dtw_distances[region_idx, :] = distances
    return dtw_distances

def compute_all_subjects(nets_all, num_subjects, num_time_windows):
    dtw_features = Parallel(n_jobs=-1)(
        delayed(compute_dtw_for_subject)(nets_all[subj_idx], num_time_windows) for subj_idx in range(num_subjects)
    )
    return np.array(dtw_features)
