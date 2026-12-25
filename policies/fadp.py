import random
from itertools import product

import pulp

from policies.policy import Policy

EPS = 1e-9


class ForwardADP(Policy):
    """
    Forward ADP with a separable, piecewise-linear concave value function.

    V_t(y) ~ sum_i V_it(y_i) is the value of the post-transshipment inventory y
    in period t: expected reward of period t plus everything after it. There is
    one approximation per period and location (thesis eq. 5.7).

    Slopes are updated with CAVE (Godfrey and Powell, 2001). The sample gradient
    has two parts (thesis section 5.4.3): the immediate reward, and the shadow
    price of the inventory carried into period t+1. The shadow price is the exact
    change in the period t+1 optimum for one unit more or less.
    """

    def __init__(self, params, breakpoints=(0, 10, 20), slopes=(100, -50, -200),
                 iterations=1000, a=5, b=0.7, seed=0):
        """
        a    : stepsize parameter, alpha_n = a / (a + n - 1)  (thesis eq. 5.2)
        b    : exploration probability in iteration n is b ** n
        seed : seed for exploration, so that training is reproducible
        """
        self.S = list(params['S'])
        self.T = params['T']
        self.h = list(params['h'])
        self.p = list(params['p'])
        self.c = params['c']
        self.rho = [list(row) for row in params['rho']]
        self.demand_sampler = params['demand_sampler']
        self.L = len(self.S)
        self.iters = iterations
        self.a = a
        self.b = b
        self.rng = random.Random(seed)
        self._set_cost(params)
        self.u = [[list(breakpoints) for _ in range(self.L)] for _ in range(self.T)]
        self.v = [[[float(s) for s in slopes] for _ in range(self.L)] for _ in range(self.T)]
        self._cache = {}
        self._learn()

    # ---------------------------------------------------------------- cost
    def _set_cost(self, params):
        """Linear cost: one unlimited segment with multiplier 1."""
        self.tc_u = [0]
        self.tc_m = [1.0]

    def arc_cost(self, i, j, qty):
        """True cost of shipping qty units from i to j (segments filled in order)."""
        total = 0.0
        for k, m in enumerate(self.tc_m):
            end = self.tc_u[k + 1] if k + 1 < len(self.tc_u) else float('inf')
            total += m * max(0, min(qty, end) - self.tc_u[k])
        return total * self.c * self.rho[i][j]

    # ------------------------------------------------------------- decision
    def value(self, t, i, y):
        """Approximate value V_it(y)."""
        u, v = self.u[t][i], self.v[t][i]
        total = 0.0
        for k in range(len(u)):
            if y <= u[k]:
                break
            end = u[k + 1] if k + 1 < len(u) else y
            total += v[k] * (min(y, end) - u[k])
        return total

    def solve(self, x, t):
        """Best transshipment in state x, period t. Returns (objective, z)."""
        return self._solve_two(x, t) if self.L == 2 else self._solve_mip(x, t)

    def _solve_two(self, x, t):
        """Two locations: exact enumeration of the net shipment q from 0 to 1."""
        best, best_q = None, 0
        for q in sorted(range(-x[1], x[0] + 1), key=abs):   # ties: ship less
            cost = self.arc_cost(0, 1, q) if q > 0 else self.arc_cost(1, 0, -q)
            val = self.value(t, 0, x[0] - q) + self.value(t, 1, x[1] + q) - cost
            if best is None or val > best + EPS:
                best, best_q = val, q
        out0, out1 = max(best_q, 0), max(-best_q, 0)
        return best, [[x[0] - out0, out0], [out1, x[1] - out1]]

    def _solve_mip(self, x, t):
        """General case: network flow, as a MILP when the cost has several segments."""
        N, K = range(self.L), len(self.tc_m)
        model = pulp.LpProblem("NetworkFlow", pulp.LpMaximize)
        z = {(i, j): pulp.LpVariable(f"z_{i}_{j}", 0, x[i], cat='Integer')
             for i in N for j in N}
        obj = []
        for i in N:
            u, v = self.u[t][i], self.v[t][i]
            g = [pulp.LpVariable(f"g_{i}_{k}", 0, u[k + 1] - u[k] if k + 1 < len(u) else None)
                 for k in range(len(u))]
            obj += [v[k] * g[k] for k in range(len(u))]
            model += pulp.lpSum(z[i, j] for j in N) == x[i]
            model += pulp.lpSum(z[j, i] for j in N) == pulp.lpSum(g)
        for i, j in product(N, N):
            if i == j:
                continue
            w = self.c * self.rho[i][j]
            if K == 1:
                obj.append(-w * self.tc_m[0] * z[i, j])
                continue
            width = [self.tc_u[k + 1] - self.tc_u[k] if k + 1 < K else x[i] for k in range(K)]
            s = [pulp.LpVariable(f"s_{i}_{j}_{k}", 0, width[k]) for k in range(K)]
            y = [pulp.LpVariable(f"y_{i}_{j}_{k}", cat='Binary') for k in range(K)]
            model += z[i, j] == pulp.lpSum(s)
            for k in range(K):
                model += s[k] <= width[k] * y[k]
                if k + 1 < K:
                    # segment k must be FULL before segment k+1 is used
                    model += s[k] >= width[k] * y[k + 1]
            obj += [-w * self.tc_m[k] * s[k] for k in range(K)]
        model += pulp.lpSum(obj)
        model.solve(pulp.PULP_CBC_CMD(msg=0, gapRel=0))
        if pulp.LpStatus[model.status] != 'Optimal':
            raise RuntimeError(f"Decision problem not solved: {pulp.LpStatus[model.status]}")
        return model.objective.value(), [[int(round(z[i, j].value())) for j in N] for i in N]

    # ------------------------------------------------------------- learning
    def _learn(self):
        for n in range(1, self.iters + 1):
            alpha = self.a / (self.a + n - 1)
            x = list(self.S)
            z = self._explore_or_solve(x, 0, n)
            for t in range(self.T):
                y = [sum(z[j][i] for j in range(self.L)) for i in range(self.L)]
                d = [int(q) for q in self.demand_sampler(t)]
                x_next = [max(y[i] - d[i], 0) for i in range(self.L)]
                last = t + 1 == self.T
                base = None if last else self.solve(x_next, t + 1)
                grads = []
                for i in range(self.L):
                    right = self.p[i] if y[i] < d[i] else -self.h[i]
                    left = self.p[i] if y[i] <= d[i] else -self.h[i]
                    if not last and y[i] >= d[i]:      # the extra unit is carried over
                        up = list(x_next)
                        up[i] += 1
                        right += self.solve(up, t + 1)[0] - base[0]
                    if not last and y[i] > d[i]:       # the removed unit was carried over
                        down = list(x_next)
                        down[i] -= 1
                        left += base[0] - self.solve(down, t + 1)[0]
                    grads.append((left, right))
                for i, (left, right) in enumerate(grads):
                    self._update_cave(t, i, y[i], left, right, alpha)
                x = x_next
                if not last:
                    z = self._explore_or_solve(x, t + 1, n)

    def _explore_or_solve(self, x, t, n):
        if self.rng.random() < self.b ** n:
            return self._random_policy(x)
        return self.solve(x, t)[1]

    def _random_policy(self, x):
        """Random feasible transshipment. Units not shipped stay where they are."""
        z = [[0] * self.L for _ in range(self.L)]
        for i in range(self.L):
            for _ in range(x[i]):
                z[i][self.rng.randrange(self.L)] += 1
        return z

    def _update_cave(self, t, i, y, left, right, alpha):
        """CAVE update of V_it with left/right sample gradients at y."""
        if left < right:                 # possible only under concave shipping cost
            left = right = (left + right) / 2
        u, v = self.u[t][i], self.v[t][i]
        K = len(u)
        # smoothing interval [lo, hi], extended until concavity is preserved
        lo, hi = max(y - 1, 0), y + 1
        for k in range(K):
            end = u[k + 1] if k + 1 < K else float('inf')
            if u[k] < y and v[k] < (1 - alpha) * v[self._seg(u, y - 1)] + alpha * left:
                lo = min(lo, u[k])
            if end > y and v[k] > (1 - alpha) * v[self._seg(u, y)] + alpha * right:
                hi = max(hi, end if end != float('inf') else max(u[k] + 1, y + 1))
        for bp in (lo, y, hi):
            if bp not in u:
                k = self._seg(u, bp)
                u.insert(k + 1, bp)
                v.insert(k + 1, v[k])    # splitting a segment keeps its slope
        for k in range(len(u)):
            if lo <= u[k] < y:
                v[k] = (1 - alpha) * v[k] + alpha * left
            elif y <= u[k] < hi:
                v[k] = (1 - alpha) * v[k] + alpha * right
        self._make_concave(u, v)

    @staticmethod
    def _seg(u, q):
        """Index of the segment that contains the unit from q to q+1."""
        return max((k for k in range(len(u)) if u[k] <= q), default=0)

    @staticmethod
    def _make_concave(u, v):
        """Pool adjacent slopes that violate concavity (width-weighted average)."""
        blocks = []
        for k in range(len(v)):
            w = u[k + 1] - u[k] if k + 1 < len(u) else 1
            blocks.append([v[k], w, 1])
            while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
                b, a = blocks.pop(), blocks.pop()
                w = a[1] + b[1]
                blocks.append([(a[0] * a[1] + b[0] * b[1]) / w, w, a[2] + b[2]])
        v[:] = [s for s, _, n in blocks for _ in range(n)]

    def __call__(self, x, t, d):
        key = (t, tuple(int(q) for q in x))
        if key not in self._cache:
            self._cache[key] = self.solve(list(key[1]), t)[1]
        return self._cache[key]
