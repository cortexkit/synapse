// Adapted from the PP-DocLayoutV4 image processor in Hugging Face Transformers.
// Copyright 2026 The PaddlePaddle Team and The HuggingFace Inc. team.
// SPDX-License-Identifier: Apache-2.0

type Edge = (usize, usize, f32);

/// Rank the selected queries, which must be in ascending query index order.
pub(super) fn ranks(
    queries: &[usize],
    relative: &[f32],
    successor: &[f32],
    stride: usize,
) -> Vec<usize> {
    let n = queries.len();
    if n <= 1 {
        return vec![0; n];
    }
    let mut edges = Vec::new();
    let mut scores = vec![vec![0.0; n]; n];
    let mut votes = vec![0.0; n];
    for (i, &source) in queries.iter().enumerate() {
        for (j, &target) in queries.iter().enumerate() {
            if i == j {
                continue;
            }
            let at = source * stride + target;
            if successor[at] > 0.0 {
                edges.push((i, j, successor[at]));
            }
            let logit = relative[at];
            let e = (-logit.abs()).exp();
            let score = if logit >= 0.0 { 1.0 } else { e } / (1.0 + e);
            scores[i][j] = score;
            votes[j] += score;
        }
    }
    remove_cycles(n, &mut edges);
    let mut groups = components(n, &edges);
    for group in &mut groups {
        if group.len() > 1 {
            *group = topological_sort(n, group, &edges, &scores);
        }
    }
    // Keep component discovery order when their mean votes tie.
    let vote = |group: &[usize]| group.iter().map(|&i| votes[i]).sum::<f32>() / group.len() as f32;
    groups.sort_by(|a, b| vote(a).total_cmp(&vote(b)));
    let mut ranks = vec![0; n];
    for (rank, node) in groups.into_iter().flatten().enumerate() {
        ranks[node] = rank;
    }
    ranks
}

fn first_cycle(n: usize, edges: &[Edge]) -> Option<Vec<usize>> {
    fn visit(
        node: usize,
        graph: &[Vec<usize>],
        state: &mut [u8],
        path: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        state[node] = 1;
        path.push(node);
        for &neighbor in &graph[node] {
            match state[neighbor] {
                0 => {
                    if let Some(cycle) = visit(neighbor, graph, state, path) {
                        return Some(cycle);
                    }
                }
                1 => {
                    let start = path.iter().position(|&i| i == neighbor).unwrap();
                    return Some(path[start..].to_vec());
                }
                _ => {}
            }
        }
        path.pop();
        state[node] = 2;
        None
    }

    let mut graph = vec![Vec::new(); n];
    for &(source, target, _) in edges {
        graph[source].push(target);
    }
    let mut state = vec![0; n];
    let mut path = Vec::new();
    for node in 0..n {
        if state[node] == 0 {
            if let Some(cycle) = visit(node, &graph, &mut state, &mut path) {
                return Some(cycle);
            }
        }
    }
    None
}

fn remove_cycles(n: usize, edges: &mut Vec<Edge>) {
    // Search again after each removal: overlapping cycles can otherwise cause
    // the decoder to discard more successor relations than it needs to.
    while let Some(cycle) = first_cycle(n, edges) {
        let weakest = cycle
            .iter()
            .zip(cycle.iter().cycle().skip(1))
            .map(|(&from, &to)| {
                edges
                    .binary_search_by_key(&(from, to), |&(a, b, _)| (a, b))
                    .unwrap()
            })
            .min_by(|&a, &b| edges[a].2.total_cmp(&edges[b].2))
            .unwrap();
        edges.remove(weakest);
    }
}

fn components(n: usize, edges: &[Edge]) -> Vec<Vec<usize>> {
    fn root(parent: &[usize], mut x: usize) -> usize {
        while parent[x] != x {
            x = parent[x];
        }
        x
    }
    let mut parent: Vec<_> = (0..n).collect();
    for &(a, b, _) in edges {
        let (a, b) = (root(&parent, a), root(&parent, b));
        parent[a.max(b)] = a.min(b);
    }
    let mut groups = vec![Vec::new(); n];
    for node in 0..n {
        groups[root(&parent, node)].push(node);
    }
    groups.retain(|group| !group.is_empty());
    groups
}

fn topological_sort(n: usize, nodes: &[usize], edges: &[Edge], scores: &[Vec<f32>]) -> Vec<usize> {
    let mut in_degree = vec![0; n];
    let mut graph = vec![Vec::new(); n];
    for &(a, b, _) in edges {
        if nodes.binary_search(&a).is_ok() {
            graph[a].push(b);
            in_degree[b] += 1;
        }
    }
    let mut candidates: Vec<_> = nodes
        .iter()
        .copied()
        .filter(|&i| in_degree[i] == 0)
        .collect();
    let mut order = Vec::with_capacity(nodes.len());
    while !candidates.is_empty() {
        let vote = |i: usize| candidates.iter().map(|&j| scores[i][j]).sum::<f32>();
        let mut best = 0;
        if candidates.len() > 1 {
            let mut best_score = vote(candidates[0]);
            for (index, &node) in candidates.iter().enumerate().skip(1) {
                let score = vote(node);
                if score > best_score || (score == best_score && node < candidates[best]) {
                    best = index;
                    best_score = score;
                }
            }
        }
        let best = candidates.remove(best);
        order.push(best);
        for &neighbor in &graph[best] {
            in_degree[neighbor] -= 1;
            if in_degree[neighbor] == 0 {
                candidates.push(neighbor);
            }
        }
    }
    for &node in nodes {
        if !order.contains(&node) {
            order.push(node);
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tied_cycle_removes_first_traversed_edge() {
        let successor = [0., 1., 0., 0., 0., 1., 1., 0., 0.];
        assert_eq!(ranks(&[0, 1, 2], &[0.; 9], &successor, 3), [2, 0, 1]);
    }

    #[test]
    fn components_follow_mean_relative_votes() {
        let successor = [
            0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.,
        ];
        let relative = [
            0., 0., -4., -4., 0., 0., -4., -4., 4., 4., 0., 0., 4., 4., 0., 0.,
        ];
        assert_eq!(ranks(&[0, 1, 2, 3], &relative, &successor, 4), [2, 3, 0, 1]);
        assert_eq!(ranks(&[0, 1, 2, 3], &[0.; 16], &successor, 4), [0, 1, 2, 3]);
    }

    #[test]
    fn topological_ties_follow_query_index_not_edge_insertion() {
        let successor = [
            0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 0.,
        ];
        assert_eq!(ranks(&[0, 1, 2, 3], &[0.; 16], &successor, 4), [0, 1, 2, 3]);
    }
}
