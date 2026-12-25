from policies.fadp import ForwardADP


class ForwardADP_C(ForwardADP):
    """Forward ADP with a piecewise-linear concave transshipment cost."""

    def _set_cost(self, params):
        self.tc_u = list(params['tc_u'])
        self.tc_m = list(params['tc_m'])
        if len(self.tc_u) != len(self.tc_m):
            raise ValueError("tc_u and tc_m must have the same length (last segment is unlimited).")
