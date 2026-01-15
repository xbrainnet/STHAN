import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import networkx as nx
import community as community_louvain
from sklearn.neighbors import NearestNeighbors
from joblib import Parallel, delayed

def compute_correlation(Z):
    Z_mean = Z - Z.mean(dim=-1, keepdim=True)
    cov_matrix = torch.matmul(Z_mean, Z_mean.transpose(-1, -2))
    std_matrix = torch.sqrt(torch.diagonal(cov_matrix, dim1=-2, dim2=-1))
    corr_matrix = cov_matrix / (std_matrix.unsqueeze(-1) * std_matrix.unsqueeze(-2) + 1e-8)
    return corr_matrix

def knn_hypergraph_association_matrix(X, k):
    batch_size, num_nodes, num_features = X.shape
    num_hyperedges = num_nodes
    association_matrix = np.zeros((batch_size, num_nodes, num_hyperedges), dtype=np.float32)
    
    def process_single_batch(batch, x_batch):
        nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='auto').fit(x_batch)
        distances, indices = nbrs.kneighbors(x_batch)
        for idx in range(indices.shape[0]):
            hyperedge = indices[idx][1:]
            association_matrix[batch, idx, idx] = 1
            for neighbor in hyperedge:
                association_matrix[batch, neighbor, idx] = 1

    Parallel(n_jobs=-1)(delayed(process_single_batch)(batch, X[batch]) for batch in range(batch_size))
    return association_matrix

def louvain_hypergraph_louvain_association_matrix(batch_data):
    num_samples, num_nodes, _ = batch_data.shape
    partitions = []
    max_hyperedges = 0
    for i in range(num_samples):
        adj_matrix = batch_data[i]
        G = nx.from_numpy_array(adj_matrix)
        partition = community_louvain.best_partition(G)
        partitions.append(partition)
        max_hyperedges = max(max_hyperedges, max(partition.values()) + 1)

    adjacency_matrices = np.zeros((num_samples, num_nodes, max_hyperedges))
    for i in range(num_samples):
        partition = partitions[i]
        for node, community in partition.items():
            adjacency_matrices[i, node, community] = 1
    
    return adjacency_matrices

def HyperGraphConstruction(Z, k):
    corr_matrix = compute_correlation(Z)
    knn_H = knn_hypergraph_association_matrix(corr_matrix.detach().cpu().numpy(), k)
    Louvain_H = louvain_hypergraph_louvain_association_matrix(knn_H)
    result = np.concatenate((knn_H, Louvain_H), axis=2)
    result = torch.from_numpy(result).to(torch.float32).to(Z.device)
    return result
