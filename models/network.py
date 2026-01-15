import torch
import torch.nn as nn
import torch.nn.functional as F
from models.layers import TemporalTransformerEncoderLayer, SpatialTransformerEncoderLayer
from utils.hypergraph import HyperGraphConstruction

class MyNetwork(nn.Module):
    def __init__(self, num_regions, embed_dim, num_heads, ff_dim, k, device):
        super(MyNetwork, self).__init__()
        self.temporal_encoders = nn.ModuleList([
            TemporalTransformerEncoderLayer(embed_dim, num_heads, ff_dim) for _ in range(num_regions)])
        self.l0 = nn.Linear(10, 200)

        self.spatial_encoder = SpatialTransformerEncoderLayer(embed_dim, num_heads, ff_dim, device)

        self.avgpool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.f1 = nn.Flatten()

        self.l1 = nn.Linear(6525, 2048)
        self.bn1 = torch.nn.BatchNorm1d(2048, eps=1e-05)
        self.d1 = nn.Dropout(p=0.5)

        self.l2 = nn.Linear(2048, 512)
        self.bn2 = torch.nn.BatchNorm1d(512, eps=1e-05)
        self.d2 = nn.Dropout(p=0.5)

        self.l3 = nn.Linear(512, 128)
        self.bn3 = torch.nn.BatchNorm1d(128, eps=1e-05)
        self.d3 = nn.Dropout(p=0.5)

        self.classifier = nn.Linear(128, 2)

    def forward(self, x, dtw_features, k):
        batch_size = x.size(0)
        temporal_features = []
        for i in range(x.size(1)):
            temporal_features.append(self.temporal_encoders[i](x[:, i, :]))
        
        temporal_fea = torch.cat(temporal_features, dim=0).permute(1, 2, 0)
        prior_knowledge = self.l0(dtw_features)
        com_fea = temporal_fea * prior_knowledge

        hyper_edge = HyperGraphConstruction(com_fea, k)
        spatial_features, _ = self.spatial_encoder(com_fea, hyper_edge)
        
        result = torch.cat((temporal_fea, spatial_features), dim=2)
        pooled_features = self.avgpool(result)
        
        if x.size(0) != 1:
            out = self.f1(pooled_features)
            out = self.d1(F.relu(self.bn1(self.l1(out))))
            out = self.d2(F.relu(self.bn2(self.l2(out))))
            out = self.d3(F.relu(self.bn3(self.l3(out))))
            out = self.classifier(out)
            out = F.log_softmax(out, dim=1)
        else:
            out = self.f1(pooled_features)
            out = self.d1(F.relu(self.l1(out)))
            out = self.d2(F.relu(self.l2(out)))
            out = self.d3(F.relu(self.l3(out)))
            out = self.classifier(out)
            out = F.log_softmax(out, dim=1)

        return out
