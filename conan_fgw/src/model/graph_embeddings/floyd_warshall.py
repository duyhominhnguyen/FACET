import torch

def floyd_warshall(adj: torch.Tensor):
    """
    adj: (n,n) adjacency matrix on CUDA (or CPU) with
         adj[i,i]=0, adj[i,j]>0 for edges and adj[i,j]=0 meaning no edge.
    Returns:
        M:    (n,n) shortest-path distances
        path: (n,n,int64) pivot indices, path[i,j]=k means best i→j goes via k
    """
    # pick device & dtype
    device = adj.device
    n = adj.size(0)
    assert adj.ndim == 2 and adj.size(1) == n

    # Make a working copy of distances
    M = adj.clone().to(device)

    # Define a large "infinity"
    INF = 510

    # Initialize unreachable distances to INF, but keep diagonal = 0
    # mask = zeros off-diagonal
    eye = torch.eye(n, dtype=torch.bool, device=device)
    no_edge = (M == 0) & ~eye
    M[no_edge] = INF

    # Initialize path table to -1
    path = torch.full((n, n), -1, dtype=torch.int64, device=device)

    # Main loop: for each k, see if going i→k→j is shorter than current i→j
    for k in range(n):
        # broadcasted pairwise sum: dist_i→k + dist_k→j
        # M[:, k] is shape (n,), unsqueeze to (n,1)
        # M[k, :] is shape (n,), unsqueeze to (1,n)
        dist_ik = M[:, k].unsqueeze(1)      # shape (n,1)
        dist_kj = M[k, :].unsqueeze(0)      # shape (1,n)
        via_k = dist_ik + dist_kj           # shape (n,n)

        # find where via_k is better
        better = via_k < M

        # update distances and record that the best pivot is k
        M[better]    = via_k[better]
        path[better] = k

    unreachable = M >= 510
    path[unreachable] = 510
    M[unreachable] = 510

    return M, path
