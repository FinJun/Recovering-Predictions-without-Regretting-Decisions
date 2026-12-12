
import time
from collections import deque

import numpy as np
import scipy
import torch
import torch.nn as nn
import gurobipy as gp
from gurobipy import GRB
from tqdm import tqdm


class LAVALoss(nn.Module):
    def __init__(self, threshold=0.0, paper_reduction=False):
        super().__init__()
        self.threshold = threshold
        self.paper_reduction = bool(paper_reduction)

    def forward(self, cp, adj_verts, w_rel, mm=1, neighbor_weights=None):
        diffs = (adj_verts - w_rel.unsqueeze(1)) * mm * cp.unsqueeze(1)
        obj_diffs = torch.sum(diffs, dim=-1)

        is_padding = torch.all(adj_verts == 0, dim=-1)
        if self.paper_reduction:
            clipped = torch.clamp_min(obj_diffs, self.threshold)
            clipped = torch.where(
                is_padding, torch.zeros_like(clipped), clipped)
            if neighbor_weights is not None:
                clipped = clipped * neighbor_weights
            return clipped.sum(dim=1).mean()

        obj_diffs = torch.where(
            obj_diffs < self.threshold, torch.zeros_like(obj_diffs), obj_diffs)
        obj_diffs = torch.where(
            is_padding, torch.zeros_like(obj_diffs), obj_diffs)
        return obj_diffs.mean()


def find_partial_lexipos(A, required_rows):
    start_time = time.time()
    m, n = A.shape
    R = list(required_rows)

    pos_cols = {i: list(np.where(A[i] > 0)[0]) for i in R}
    neg_cols = {i: set(np.where(A[i] < 0)[0]) for i in R}

    R_order = sorted(R, key=lambda i: len(pos_cols[i]))

    pivots = {}
    graph = {}

    def has_cycle():
        visited = {}

        def dfs(u):
            visited[u] = 1
            for v in graph.get(u, ()):
                if visited.get(v, 0) == 1:
                    return True
                if visited.get(v, 0) == 0 and dfs(v):
                    return True
            visited[u] = 2
            return False

        for u in graph:
            if visited.get(u, 0) == 0 and dfs(u):
                return True
        return False

    def backtrack_req(k):
        if time.time() - start_time > 3:
            return None

        if k == len(R_order):
            return True
        row = R_order[k]
        for c in pos_cols[row]:
            old_graph = {u: set(v) for u, v in graph.items()}
            pivots[row] = c
            graph.setdefault(c, set())

            for prev_row in R_order[:k]:
                prev_c = pivots[prev_row]
                if c in neg_cols[prev_row]:
                    graph[prev_c].add(c)
                if prev_c in neg_cols[row]:
                    graph[c].add(prev_c)

            if not has_cycle():
                result = backtrack_req(k + 1)
                if result is None:
                    return None
                if result:
                    return True

            graph.clear()
            graph.update(old_graph)
            pivots.pop(row, None)
        return False

    if backtrack_req(0) is None:
        return None
    if not backtrack_req(0):
        return None

    P = set(pivots.values())

    extras_needed = m - len(P)
    extras = [c for c in range(n) if c not in P][:extras_needed]
    if len(extras) < extras_needed:
        return None

    S = list(P) + extras

    for c in extras:
        graph.setdefault(c, set())
        for i in R:
            if c in neg_cols[i]:
                graph[pivots[i]].add(c)

    in_deg = {c: 0 for c in S}
    for u in graph:
        for v in graph[u]:
            if v in in_deg:
                in_deg[v] += 1

    q = deque([c for c in S if in_deg[c] == 0])
    order = []
    while q:
        if time.time() - start_time > 3:
            return None

        u = q.popleft()
        order.append(u)
        for v in graph.get(u, ()):
            if v in in_deg:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    q.append(v)

    return order if len(order) == m else None


def search_for_transition_column(A, basic_indices, non_basic_indices, sol):
    while True:
        A_basic = A[:, basic_indices]
        dirs = np.linalg.solve(-A_basic, A[:, non_basic_indices])
        basic_var_values = sol[basic_indices]

        EPSILON = 1e-10

        i = np.random.choice(len(non_basic_indices))
        entering_var_index = non_basic_indices[i]

        dir = dirs[:, i]

        indices_dir_neg = np.where(dir < -EPSILON)[0]
        basic_var_values_dir_neg = basic_var_values[indices_dir_neg]
        negative_dir_values = dir[indices_dir_neg]
        ratios = -basic_var_values_dir_neg / negative_dir_values

        if ratios.size != 0:
            min_ratio = np.min(ratios)
            min_ratio_indices = indices_dir_neg[np.where(ratios == min_ratio)[0]]
            if min_ratio > 0:
                break
            else:
                min_ratio_index = np.random.choice(min_ratio_indices)
                leaving_var_index = basic_indices[min_ratio_index]

                new_basic_indices = np.copy(basic_indices)
                new_basic_indices[min_ratio_index] = entering_var_index
                new_non_basic_indices = np.copy(non_basic_indices)
                new_non_basic_indices[i] = leaving_var_index

                basic_indices = new_basic_indices
                non_basic_indices = new_non_basic_indices

    return basic_indices, non_basic_indices


def is_lexicofeasible(A):
    for row in A:
        non_zero_elements = row[row != 0]
        if (len(non_zero_elements) > 0 and non_zero_elements[0] <= 0):
            return False
    return True


def convert_to_slack_form(model):
    slack_model = gp.Model("Slack_Form")
    slack_model.setParam('OutputFlag', 0)

    var_map = {v.varName: slack_model.addVar(lb=v.lb, vtype='C', name=v.varName)
               for v in model.getVars()}

    slack_model.update()

    for i, constr in enumerate(model.getConstrs()):
        sense = constr.sense
        lhs = gp.LinExpr()
        row = model.getRow(constr)
        for j in range(row.size()):
            lhs += row.getCoeff(j) * var_map[row.getVar(j).varName]
        rhs = constr.rhs

        if sense == GRB.LESS_EQUAL:
            slack_var = slack_model.addVar(lb=0, name=f"slack_{i}")
            slack_model.addConstr(lhs + slack_var == rhs)
        elif sense == GRB.GREATER_EQUAL:
            slack_var = slack_model.addVar(lb=0, name=f"slack_{i}")
            slack_model.addConstr(-lhs + slack_var == -rhs)
        else:
            slack_model.addConstr(lhs == rhs)

    for var in model.getVars():
        if var.ub != float('inf'):
            slack_var = slack_model.addVar(lb=0, name=f"slack_{var.varName}_ub")
            slack_model.addConstr(var_map[var.varName] + slack_var == var.ub)

    obj_expr = gp.LinExpr()
    for var in model.getVars():
        obj_expr += var.obj * var_map[var.varName]
    slack_model.setObjective(obj_expr, model.ModelSense)

    slack_model.update()
    return slack_model


def get_constraints_matrix(model):
    xs = model.getVars()
    A = []
    b = []
    for constr in model.getConstrs():
        if constr.sense != GRB.EQUAL:
            raise Exception("Constraints must be in form Ax == b")
        a_i = []
        for x in xs:
            a_i.append(model.getCoeff(constr, x))
        b_i = constr.rhs
        A.append(a_i)
        b.append(b_i)
    return np.array(A), np.array(b)


def get_adjacent_vertices_non_degenerate_case(A, basic_indices, non_basic_indices, sol, use_scipy):
    A_basic = A[:, basic_indices]

    if use_scipy:
        dirs = scipy.linalg.solve(-A_basic, A[:, non_basic_indices])
    else:
        dirs = np.linalg.solve(-A_basic, A[:, non_basic_indices])

    basic_var_values = sol[basic_indices]

    adjacent_vertices = []
    for i, entering_var_index in enumerate(non_basic_indices):
        dir = dirs[:, i]

        indices_dir_neg = np.where(dir < 0)[0]
        basic_var_values_dir_neg = basic_var_values[indices_dir_neg]
        negative_dir_values = dir[indices_dir_neg]
        ratios = -basic_var_values_dir_neg / negative_dir_values

        if ratios.size != 0:
            min_ratio = np.min(ratios)
            complete_dir = np.zeros(A.shape[1])
            complete_dir[basic_indices] = dir
            complete_dir[entering_var_index] = 1
            new_sol = sol + min_ratio * complete_dir
            adjacent_vertices.append(new_sol)

    return adjacent_vertices


def get_adjacent_vertices_degenerate_case_helper(A, basic_indices, non_basic_indices, sol, t, B_hat, use_scipy):
    A_basic = A[:, basic_indices]

    if use_scipy:
        B_hat_prime = scipy.linalg.solve(A_basic, B_hat)
    else:
        B_hat_prime = np.linalg.solve(A_basic, B_hat)

    basic_var_values = sol[basic_indices]
    A_non_basic = A[:, non_basic_indices]

    if use_scipy:
        dirs = scipy.linalg.solve(A_basic, A_non_basic)
    else:
        dirs = np.linalg.solve(A_basic, A_non_basic)

    t_index = np.where(non_basic_indices == t)[0]
    x_B = sol[basic_indices]

    EPSILON = 1e-10

    indices_basic_var_zero = np.where(basic_var_values == 0)[0]
    transition_column = dirs[indices_basic_var_zero, :]
    transition_column = transition_column[:, t_index]
    assert np.all(transition_column <= EPSILON), "Transition column must have all elements <= 0"

    adjacent_vertices = []
    new_basic_indices_list = []
    new_non_basic_indices_list = []

    for j, entering_var_index in enumerate(non_basic_indices):
        dir = dirs[:, j]
        indices_dir_pos = np.where(dirs[:, j] > EPSILON)[0]
        basic_var_values_dir_pos = basic_var_values[indices_dir_pos]
        positive_dir_values = dir[indices_dir_pos]
        ratios = basic_var_values_dir_pos / positive_dir_values

        if ratios.size != 0:
            min_ratio = np.min(ratios)
            min_ratio_indices = indices_dir_pos[np.where(ratios == min_ratio)[0]]

            if min_ratio > 0:
                complete_dir = np.zeros(A.shape[1])
                complete_dir[basic_indices] = dirs[:, j]
                complete_dir[entering_var_index] = -1
                new_sol = sol - min_ratio * complete_dir
                adjacent_vertices.append(new_sol)

            elif min_ratio == 0:
                ratios_2 = dirs[min_ratio_indices, t_index] / dirs[min_ratio_indices, j]
                max_value = np.max(ratios_2)
                num_maximizers = np.sum(ratios_2 == max_value)
                if num_maximizers == 1:
                    i = min_ratio_indices[np.argmax(ratios_2)]
                else:
                    indices = [q for q in range(len(ratios_2)) if ratios_2[q] == max_value]

                    candidates = min_ratio_indices[indices]

                    lex_vectors = []
                    for i in candidates:
                        ratio = x_B[i] / dir[i]
                        row_vector = B_hat_prime[i, :] / dir[i]
                        lex_vector = np.concatenate([[ratio], row_vector])
                        lex_vectors.append((i, lex_vector))

                    i = min(lex_vectors, key=lambda x: tuple(x[1]))[0]

                leaving_var_index = basic_indices[i]
                new_basic_indices = np.copy(basic_indices)
                new_basic_indices[i] = entering_var_index
                new_non_basic_indices = np.copy(non_basic_indices)
                new_non_basic_indices[j] = leaving_var_index

                new_basic_indices_list.append(new_basic_indices)
                new_non_basic_indices_list.append(new_non_basic_indices)

    return adjacent_vertices, new_basic_indices_list, new_non_basic_indices_list


def get_adjacent_vertices_degenerate_case(
        A, basic_indices, non_basic_indices, sol, use_scipy, use_tnp_rule,
        return_diagnostics=False, basis_cap=250):
    basis_cap = int(basis_cap)
    if basis_cap <= 0:
        raise ValueError("basis_cap must be positive")
    basic_indices = np.array(sorted(basic_indices))
    non_basic_indices = np.array(sorted(non_basic_indices))

    t_found = False
    while not t_found:
        A_basic = A[:, basic_indices]
        basic_var_values = sol[basic_indices]
        A_non_basic = A[:, non_basic_indices]

        if use_scipy:
            dirs = scipy.linalg.solve(A_basic, A_non_basic)
        else:
            dirs = np.linalg.solve(A_basic, A_non_basic)

        indices_basic_var_zero = np.where(basic_var_values == 0)[0]
        dirs_indices_basic_var_zero = dirs[indices_basic_var_zero, :]
        indices_transition_columns = np.where(np.all(dirs_indices_basic_var_zero <= 0, axis=0))[0]
        if len(indices_transition_columns) > 0:
            t_found = True
        else:
            basic_indices, non_basic_indices = search_for_transition_column(A, basic_indices, non_basic_indices, sol)

    t = non_basic_indices[indices_transition_columns][0]

    B = A[:, basic_indices]
    B_inv = np.linalg.inv(B)
    x_B = sol[basic_indices]
    elements_still_to_fix = np.where(x_B == 0)[0]

    if use_tnp_rule:
        tmp = B_inv @ -A
        cols = find_partial_lexipos(tmp, required_rows=elements_still_to_fix)
        if cols is not None:
            basic_indices_2 = cols
            B_hat = -A[:, basic_indices_2]

            if use_scipy:
                B_hat_prime = scipy.linalg.solve(B, B_hat)
            else:
                B_hat_prime = np.linalg.solve(B, B_hat)

            B_inv_L = np.concatenate([np.expand_dims(x_B, axis=1), B_hat_prime], axis=1)
            if not is_lexicofeasible(B_inv_L):
                raise ValueError("Lexicofeasibility check failed")
        else:
            B_hat = A[:, basic_indices]
    else:
        B_hat = A[:, basic_indices]

    all_adjacent_vertices = set()
    visited_bases = {tuple(sorted(basic_indices))}

    queue = [(basic_indices, non_basic_indices)]
    iteration = 0
    while queue:
        iteration += 1
        if iteration > basis_cap:
            break
        curr_basic_indices, curr_non_basic_indices = queue.pop(0)

        adjacent_vertices, new_basic_indices_list, new_non_basic_indices_list = get_adjacent_vertices_degenerate_case_helper(
            A, curr_basic_indices, curr_non_basic_indices, sol, t, B_hat, use_scipy
        )

        for adjacent_vertex in adjacent_vertices:
            all_adjacent_vertices.add(tuple(adjacent_vertex))

        for new_basic_indices, new_non_basic_indices in zip(new_basic_indices_list, new_non_basic_indices_list):
            new_basic_indices_tuple = tuple(sorted(new_basic_indices))
            if new_basic_indices_tuple not in visited_bases:
                visited_bases.add(new_basic_indices_tuple)
                queue.append((sorted(new_basic_indices), sorted(new_non_basic_indices)))

    diagnostics = {
        "degenerate": True,
        "bases_explored": min(iteration, basis_cap),
        "cap_hit": bool(queue),
        "queue_remaining": len(queue),
        "basis_cap": basis_cap,
    }
    if return_diagnostics:
        return all_adjacent_vertices, diagnostics
    return all_adjacent_vertices


def get_adjacent_vertices(
        slack_model, A, return_diagnostics=False, basis_cap=250):
    all_vars = slack_model.getVars()
    sol = np.array([var.x for var in all_vars])

    basis_status = np.array([var.VBasis for var in all_vars])
    basic_indices = np.where(basis_status == 0)[0]
    non_basic_indices = np.where(basis_status != 0)[0]

    sigma = np.sum(sol[basic_indices] < 1e-10)

    use_scipy = True

    if sigma == 0:
        vertices = get_adjacent_vertices_non_degenerate_case(
            A, basic_indices, non_basic_indices, sol, use_scipy)
        if return_diagnostics:
            return vertices, {
                "degenerate": False, "bases_explored": 1,
                "cap_hit": False, "queue_remaining": 0,
                "basis_cap": None,
            }
        return vertices
    else:
        try:
            use_tnp_rule = True
            return get_adjacent_vertices_degenerate_case(
                A, basic_indices, non_basic_indices, sol, use_scipy,
                use_tnp_rule, return_diagnostics=return_diagnostics,
                basis_cap=basis_cap)
        except ValueError:
            use_tnp_rule = False
            return get_adjacent_vertices_degenerate_case(
                A, basic_indices, non_basic_indices, sol, use_scipy,
                use_tnp_rule, return_diagnostics=return_diagnostics,
                basis_cap=basis_cap)


def compute_adjacent_vertices_for_instance(opt_model, sol, cost, slack_model, A, num_vars, cache):
    cache_key = tuple(sol)

    if cache_key in cache:
        return cache[cache_key]

    slack_model_obj = gp.quicksum(cost[k] * slack_model.getVars()[k] for k in range(num_vars))
    slack_model.setObjective(slack_model_obj, opt_model._model.ModelSense)
    slack_model.optimize()

    if slack_model.Status != GRB.OPTIMAL:
        cache[cache_key] = []
        return []

    adjacent_vertices = get_adjacent_vertices(slack_model, A)
    adjacent_vertices = [np.array(av) for av in adjacent_vertices]

    for j in range(len(adjacent_vertices)):
        adjacent_vertices[j] = adjacent_vertices[j][:num_vars]

    adjacent_vertices = list({tuple(arr.tolist()): arr for arr in adjacent_vertices}.values())

    if len(adjacent_vertices) > 1:
        sol_array = np.array(sol)
        adjacent_vertices = [v for v in adjacent_vertices if not np.array_equal(v, sol_array)]

    cache[cache_key] = adjacent_vertices
    return adjacent_vertices


def precompute_adjacent_vertices(opt_model, costs, solutions, verbose=True):
    model = opt_model._model
    num_vars = len(model.getVars())

    t0 = time.time()
    slack_model = convert_to_slack_form(model)
    A, _ = get_constraints_matrix(slack_model)
    adj_vert_computation_time = time.time() - t0

    slack_model.optimize()

    cache = {}
    all_adj_verts = []

    iterator = tqdm(range(len(costs)), desc="Computing adjacent vertices") if verbose else range(len(costs))

    for i in iterator:
        sol = solutions[i]
        cost = costs[i]

        tic = time.time()
        try:
            adj_verts = compute_adjacent_vertices_for_instance(
                opt_model, sol, cost, slack_model, A, num_vars, cache
            )
        except Exception as e:
            adj_verts = []
        adj_vert_computation_time += time.time() - tic

        if len(adj_verts) > 0:
            all_adj_verts.append(np.array(adj_verts))
        else:
            all_adj_verts.append(np.zeros((1, num_vars)))

    return all_adj_verts, adj_vert_computation_time


def pad_adjacent_vertices(adj_verts_list):
    max_adj = max(len(av) for av in adj_verts_list)
    n_edges = adj_verts_list[0].shape[-1] if len(adj_verts_list[0]) > 0 else 0

    padded = []
    for av in adj_verts_list:
        if len(av) == 0:
            padded.append(np.zeros((max_adj, n_edges)))
        else:
            pad_size = max_adj - len(av)
            if pad_size > 0:
                padding = np.zeros((pad_size, n_edges))
                padded.append(np.vstack([av, padding]))
            else:
                padded.append(av)

    return torch.tensor(np.array(padded), dtype=torch.float32)


class shortestPathModelLAVA:
    def __init__(self, grid):
        self.grid = grid
        self.arcs = self._getArcs()
        self._model = self._getModel()
        self.modelSense = GRB.MINIMIZE

    def _getArcs(self):
        arcs = []
        for i in range(self.grid[0]):
            for j in range(self.grid[1] - 1):
                v = i * self.grid[1] + j
                arcs.append((v, v + 1))
            if i == self.grid[0] - 1:
                continue
            for j in range(self.grid[1]):
                v = i * self.grid[1] + j
                arcs.append((v, v + self.grid[1]))
        return arcs

    def _getModel(self):
        m = gp.Model("shortest path")
        m.setParam('OutputFlag', 0)
        x = m.addVars(self.arcs, name="x")
        m.modelSense = GRB.MINIMIZE

        for i in range(self.grid[0]):
            for j in range(self.grid[1]):
                v = i * self.grid[1] + j
                expr = 0
                for e in self.arcs:
                    if v == e[1]:
                        expr += x[e]
                    elif v == e[0]:
                        expr -= x[e]
                if i == 0 and j == 0:
                    m.addConstr(expr == -1)
                elif i == self.grid[0] - 1 and j == self.grid[1] - 1:
                    pass
                else:
                    m.addConstr(expr == 0)

        m.update()
        self._vars = x
        return m

    def setObj(self, cost):
        obj = gp.quicksum(cost[i] * self._vars[e] for i, e in enumerate(self.arcs))
        self._model.setObjective(obj, GRB.MINIMIZE)

    def solve(self):
        self._model.optimize()
        sol = np.array([self._vars[e].x for e in self.arcs])
        obj = self._model.objVal
        return sol, obj


class knapsackModelLAVA:
    def __init__(self, weights, capacities):
        self.weights = np.array(weights)
        self.capacities = np.array(capacities)
        self.num_items = self.weights.shape[1]
        self._model = self._getModel()
        self.modelSense = GRB.MAXIMIZE

    def _getModel(self):
        m = gp.Model("knapsack")
        m.setParam('OutputFlag', 0)
        x = m.addVars(self.num_items, name="x", lb=0, ub=1)
        m.modelSense = GRB.MAXIMIZE

        for i in range(len(self.capacities)):
            m.addConstr(
                gp.quicksum(self.weights[i, j] * x[j] for j in range(self.num_items)) <= self.capacities[i],
                name=f"cap_{i}"
            )

        m.update()
        self._vars = x
        return m

    def setObj(self, cost):
        obj = gp.quicksum(cost[j] * self._vars[j] for j in range(self.num_items))
        self._model.setObjective(obj, GRB.MAXIMIZE)

    def solve(self):
        self._model.optimize()
        sol = np.array([self._vars[j].x for j in range(self.num_items)])
        obj = self._model.objVal
        return sol, obj


class optDatasetAugmented(torch.utils.data.Dataset):
    def __init__(self, opt_model, feats, costs):
        self.opt_model = opt_model
        self.feats = feats
        self.costs = costs
        self.adjacent_vertices_cache = {}

        (self.sols, self.objs, self.relaxed_sols, self.relaxed_objs,
         self.ctrs, self.adjacent_verts, self.adj_vert_computation_time) = self._build()

    def _build(self):
        model = self.opt_model._model
        num_vars = len(model.getVars())

        sols, objs, relaxed_sols, relaxed_objs, ctrs, adjacent_verts = [], [], [], [], [], []

        t0 = time.time()
        slack_model = convert_to_slack_form(model)
        A, _ = get_constraints_matrix(slack_model)
        adj_vert_computation_time = time.time() - t0

        slack_model.optimize()

        cache = {}

        for i in tqdm(range(len(self.costs)), desc="Computing solutions and adjacent vertices"):
            cost = self.costs[i]

            self.opt_model.setObj(cost)
            sol, obj = self.opt_model.solve()

            relaxed_sol, relaxed_obj = sol, obj

            constrs = self._get_binding_constrs()

            tic = time.time()
            cache_key = tuple(sol)

            if cache_key in cache:
                adj_v = cache[cache_key]
            else:
                slack_model_obj = gp.quicksum(cost[k] * slack_model.getVars()[k] for k in range(num_vars))
                slack_model.setObjective(slack_model_obj, model.ModelSense)
                slack_model.optimize()

                if slack_model.Status == GRB.OPTIMAL:
                    adj_v = get_adjacent_vertices(slack_model, A)
                    adj_v = [np.array(av) for av in adj_v]

                    for j in range(len(adj_v)):
                        adj_v[j] = adj_v[j][:num_vars]

                    adj_v = list({tuple(arr.tolist()): arr for arr in adj_v}.values())

                    if len(adj_v) > 1:
                        sol_array = np.array(sol)
                        adj_v = [v for v in adj_v if not np.array_equal(v, sol_array)]
                else:
                    adj_v = []

                cache[cache_key] = adj_v

            adj_vert_computation_time += time.time() - tic

            sols.append(sol)
            objs.append([obj])
            relaxed_sols.append(relaxed_sol)
            relaxed_objs.append([relaxed_obj])
            ctrs.append(np.array(constrs) if constrs else np.zeros((1, num_vars)))
            adjacent_verts.append(np.array(adj_v) if len(adj_v) > 0 else np.zeros((1, num_vars)))

        return (np.array(sols), np.array(objs), np.array(relaxed_sols),
                np.array(relaxed_objs), ctrs, adjacent_verts, adj_vert_computation_time)

    def _get_binding_constrs(self):
        model = self.opt_model._model
        xs = model.getVars()
        constrs = []

        for constr in model.getConstrs():
            if abs(constr.Slack) < 1e-5:
                t_constr = [model.getCoeff(constr, x) for x in xs]
                if constr.sense == GRB.LESS_EQUAL:
                    constrs.append(t_constr)
                elif constr.sense == GRB.GREATER_EQUAL:
                    constrs.append([-c for c in t_constr])
                elif constr.sense == GRB.EQUAL:
                    constrs.append(t_constr)
                    constrs.append([-c for c in t_constr])

        for i, x in enumerate(xs):
            t_constr = [0] * len(xs)
            if x.x <= 1e-5:
                t_constr[i] = -1
                constrs.append(t_constr)
            elif x.ub != float('inf') and x.x >= x.ub - 1e-5:
                t_constr[i] = 1
                constrs.append(t_constr)

        return constrs

    def __len__(self):
        return len(self.feats)

    def __getitem__(self, index):
        return (
            torch.FloatTensor(self.feats[index]),
            torch.FloatTensor(self.costs[index]),
            torch.FloatTensor(self.sols[index]),
            torch.FloatTensor(self.objs[index]),
            torch.FloatTensor(self.relaxed_sols[index]),
            torch.FloatTensor(self.relaxed_objs[index]),
            torch.FloatTensor(self.ctrs[index]),
            torch.FloatTensor(self.adjacent_verts[index])
        )


def collate_fn_lava(batch):
    x, c, w, z, w_rel, z_rel, ctrs, adj_verts = zip(*batch)

    x = torch.stack(x, dim=0)
    c = torch.stack(c, dim=0)
    w = torch.stack(w, dim=0)
    z = torch.stack(z, dim=0)
    w_rel = torch.stack(w_rel, dim=0)
    z_rel = torch.stack(z_rel, dim=0)

    ctrs_padded = torch.nn.utils.rnn.pad_sequence(ctrs, batch_first=True, padding_value=0)
    adj_verts_padded = torch.nn.utils.rnn.pad_sequence(adj_verts, batch_first=True, padding_value=0)

    return x, c, w, z, w_rel, z_rel, ctrs_padded, adj_verts_padded
