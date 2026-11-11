import numpy as np
import torch

from nbs_pytorch.components import connected_components


def test_simple_two_components_plus_isolated_node():
    # nodes 0-1-2 form a triangle, nodes 3-4 form an edge, node 5 is isolated
    adj = torch.zeros(6, 6, dtype=torch.bool)
    for i, j in [(0, 1), (1, 2), (0, 2), (3, 4)]:
        adj[i, j] = True
    labels, sizes = connected_components(adj)

    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4]
    assert labels[5] not in (labels[0], labels[3])
    comp_sizes = {labels[0]: 3, labels[3]: 2, labels[5]: 1}
    for label, expected_size in comp_sizes.items():
        assert sizes[label] == expected_size


def test_fully_connected_graph_is_one_component():
    n = 8
    adj = torch.ones(n, n, dtype=torch.bool)
    adj.fill_diagonal_(False)
    labels, sizes = connected_components(adj)
    assert len(set(labels.tolist())) == 1
    assert sizes[labels[0]] == n


def test_empty_graph_all_isolated():
    n = 5
    adj = torch.zeros(n, n, dtype=torch.bool)
    labels, sizes = connected_components(adj)
    assert len(set(labels.tolist())) == n
    assert np.all(sizes == 1)


def test_asymmetric_adjacency_is_symmetrized():
    # a one-directional edge should still connect the two nodes
    adj = torch.zeros(3, 3, dtype=torch.bool)
    adj[0, 1] = True
    labels, _ = connected_components(adj)
    assert labels[0] == labels[1]
    assert labels[2] != labels[0]
