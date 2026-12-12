import os
import sys

import numpy as np
from scipy.optimize import nnls

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(_ROOT, "pkg") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "pkg"))

from pyepo.func.utils import gurobi_to_osqp_matrices


class ConeGeometry:
    def __init__(self, cone_model, tol=1e-5):
        _P, A, l, u, eq_mask = gurobi_to_osqp_matrices(
            cone_model._model, 0.1, return_eq_mask=True)
        self.A = np.asarray(A.toarray(), dtype=np.float64)
        self.l = np.asarray(l, dtype=np.float64)
        self.u = np.asarray(u, dtype=np.float64)
        self.eq_mask = np.asarray(eq_mask, dtype=bool)
        self.sense = int(cone_model.modelSense)
        self.n_con, self.n_var = self.A.shape
        self.n_general = self.n_con - self.n_var
        self.tol = tol

    def active_masks(self, zbar):
        z = self.A @ np.asarray(zbar, dtype=np.float64)
        lo = np.isfinite(self.l) & (np.abs(z - self.l) < self.tol)
        hi = np.isfinite(self.u) & (np.abs(z - self.u) < self.tol)
        lo = lo & ~self.eq_mask
        hi = hi & ~self.eq_mask
        return lo, hi

    def generators(self, zbar):
        lo, hi = self.active_masks(zbar)
        cols, nonneg = [], []
        for r in np.where(self.eq_mask)[0]:
            cols.append(self.A[r]); nonneg.append(False)
        for r in np.where(lo)[0]:
            cols.append(self.A[r]); nonneg.append(True)
        for r in np.where(hi)[0]:
            cols.append(-self.A[r]); nonneg.append(True)
        if cols:
            G = np.asarray(cols, dtype=np.float64).T
        else:
            G = np.zeros((self.n_var, 0))
        return G, np.asarray(nonneg, dtype=bool)

    def eliminated(self, zbar):
        z = self.A @ np.asarray(zbar, dtype=np.float64)
        lo = np.isfinite(self.l) & (np.abs(z - self.l) < self.tol)
        hi = np.isfinite(self.u) & (np.abs(z - self.u) < self.tol)
        ng = self.n_general

        cols, e_nn = [], []
        for r in range(ng):
            if self.eq_mask[r]:
                cols.append(self.A[r]); e_nn.append(False)
            elif lo[r] and not hi[r]:
                cols.append(self.A[r]); e_nn.append(True)
            elif hi[r] and not lo[r]:
                cols.append(-self.A[r]); e_nn.append(True)
            elif lo[r] and hi[r]:
                cols.append(self.A[r]); e_nn.append(False)
        E = np.asarray(cols, dtype=np.float64).T if cols else np.zeros((self.n_var, 0))

        bsign = np.zeros(self.n_var, dtype=int)
        for j in range(self.n_var):
            r = ng + j
            if self.eq_mask[r]:
                bsign[j] = 2
            elif lo[r] and not hi[r]:
                bsign[j] = +1
            elif hi[r] and not lo[r]:
                bsign[j] = -1
            elif lo[r] and hi[r]:
                bsign[j] = 2
            else:
                bsign[j] = 0
        return E, np.asarray(e_nn, dtype=bool), bsign

    def project_cost(self, zbar, cost, G=None, nonneg=None, svd_tol=1e-9):
        cost = np.asarray(cost, dtype=np.float64)
        if G is None:
            G, nonneg = self.generators(zbar)
        if G.shape[1] == 0:
            return np.zeros_like(cost), float(cost @ cost)

        target = self.sense * cost
        F = G[:, ~nonneg]
        Pmat = G[:, nonneg]

        if F.shape[1] > 0:
            Uf, s, _ = np.linalg.svd(F, full_matrices=False)
            Uf = Uf[:, s > svd_tol]
        else:
            Uf = np.zeros((self.n_var, 0))

        def Qperp(V):
            if Uf.shape[1] == 0:
                return V
            return V - Uf @ (Uf.T @ V)

        if Pmat.shape[1] > 0:
            A = Qperp(Pmat)
            bvec = Qperp(target)
            mu, _res = nnls(A, bvec)
            Pmu = Pmat @ mu
        else:
            Pmu = np.zeros(self.n_var)

        resid = target - Pmu
        u_rec = Pmu + (Uf @ (Uf.T @ resid) if Uf.shape[1] > 0 else 0.0)
        c_rec = self.sense * u_rec
        dist2 = float(np.sum((cost - c_rec) ** 2))
        return c_rec, dist2


def decisions(decision_model, C_hat):
    zbars = []
    C_hat = np.asarray(C_hat, dtype=np.float64)
    for i in range(C_hat.shape[0]):
        decision_model.setObj(C_hat[i])
        z, _ = decision_model.solve()
        zbars.append(np.asarray(z, dtype=np.float64))
    return zbars


def recoverability(C_hat, C_true, dist2_list):
    C_hat = np.asarray(C_hat); C_true = np.asarray(C_true)
    denom = float(np.sum((C_hat - C_true) ** 2))
    num = float(np.sum(dist2_list))
    if denom < 1e-12:
        return 0.0
    return 1.0 - num / denom
