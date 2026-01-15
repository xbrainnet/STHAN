from torch.utils.data import Dataset

class DataSet(Dataset):
    def __init__(self, nets_all, dtw_features, labels):
        super(DataSet, self).__init__()
        self.nets_all = nets_all
        self.dtw_features = dtw_features
        self.labels = labels

    def __getitem__(self, item):
        nets = self.nets_all[item]
        labels = self.labels[item]
        dtw = self.dtw_features[item]
        return nets, dtw, labels

    def __len__(self):
        return self.nets_all.shape[0]
