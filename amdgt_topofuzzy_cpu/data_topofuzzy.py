import numpy as np
import torch
import dgl
import networkx as nx

from data_preprocess import data_processing, get_data, k_fold, k_matrix


def fuzzy_consensus(sim_a, sim_b):
    return 0.5 * (sim_a + sim_b) + 0.5 * np.minimum(sim_a, sim_b)


def _zscore(matrix):
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (matrix - mean) / std


def compute_topology_features(similarity_matrix, neighbor):
    knn_matrix = k_matrix(similarity_matrix, neighbor).astype(np.float32)
    topo_matrix = knn_matrix.copy()
    np.fill_diagonal(topo_matrix, 0.0)

    graph = nx.from_numpy_array(topo_matrix)

    degree = np.array([graph.degree(node) for node in graph.nodes()], dtype=np.float32)
    weighted_degree = np.array(
        [graph.degree(node, weight="weight") for node in graph.nodes()],
        dtype=np.float32,
    )
    clustering = np.array(list(nx.clustering(graph, weight="weight").values()), dtype=np.float32)
    pagerank = np.array(list(nx.pagerank(graph, weight="weight").values()), dtype=np.float32)

    core_graph = graph.copy()
    core_graph.remove_edges_from(nx.selfloop_edges(core_graph))
    if core_graph.number_of_edges() > 0:
        core_dict = nx.core_number(core_graph)
        core_number = np.array([core_dict[node] for node in graph.nodes()], dtype=np.float32)
    else:
        core_number = np.zeros(len(graph.nodes()), dtype=np.float32)

    stats = np.stack([degree, weighted_degree, clustering, pagerank, core_number], axis=1)
    return _zscore(stats).astype(np.float32), knn_matrix


def prepare_topofuzzy_data(args):
    data = get_data(args)
    args.drug_number = data["drug_number"]
    args.disease_number = data["disease_number"]
    args.protein_number = data["protein_number"]

    data = data_processing(data, args)
    data = k_fold(data, args)

    data["drug_fuzzy"] = fuzzy_consensus(data["drf"], data["drg"]).astype(np.float32)
    data["disease_fuzzy"] = fuzzy_consensus(data["dip"], data["dig"]).astype(np.float32)

    drug_topo, drug_knn = compute_topology_features(data["drug_fuzzy"], args.neighbor)
    disease_topo, disease_knn = compute_topology_features(data["disease_fuzzy"], args.neighbor)

    data["drug_topo"] = drug_topo
    data["disease_topo"] = disease_topo
    data["drug_knn"] = drug_knn
    data["disease_knn"] = disease_knn

    return data


def build_similarity_graphs(data):
    drug_graph = dgl.from_networkx(nx.from_numpy_array(data["drug_knn"]))
    drug_graph.ndata["sim"] = torch.from_numpy(data["drug_fuzzy"]).float()
    drug_graph.ndata["topo"] = torch.from_numpy(data["drug_topo"]).float()

    disease_graph = dgl.from_networkx(nx.from_numpy_array(data["disease_knn"]))
    disease_graph.ndata["sim"] = torch.from_numpy(data["disease_fuzzy"]).float()
    disease_graph.ndata["topo"] = torch.from_numpy(data["disease_topo"]).float()

    return drug_graph, disease_graph


def build_bidirectional_heterograph(data, train_drug_disease):
    drdi = np.asarray(train_drug_disease, dtype=np.int64)
    drpr = np.asarray(data["drpr"], dtype=np.int64)
    dipr = np.asarray(data["dipr"], dtype=np.int64)

    heterograph_dict = {
        ("drug", "drug_disease", "disease"): (drdi[:, 0], drdi[:, 1]),
        ("disease", "disease_drug", "drug"): (drdi[:, 1], drdi[:, 0]),
        ("drug", "drug_protein", "protein"): (drpr[:, 0], drpr[:, 1]),
        ("protein", "protein_drug", "drug"): (drpr[:, 1], drpr[:, 0]),
        ("disease", "disease_protein", "protein"): (dipr[:, 0], dipr[:, 1]),
        ("protein", "protein_disease", "disease"): (dipr[:, 1], dipr[:, 0]),
    }
    node_dict = {
        "drug": data["drug_number"],
        "disease": data["disease_number"],
        "protein": data["protein_number"],
    }
    return dgl.heterograph(heterograph_dict, num_nodes_dict=node_dict)


def get_feature_dict(data):
    return {
        "drug": torch.from_numpy(data["drugfeature"]).float(),
        "disease": torch.from_numpy(data["diseasefeature"]).float(),
        "protein": torch.from_numpy(data["proteinfeature"]).float(),
    }
