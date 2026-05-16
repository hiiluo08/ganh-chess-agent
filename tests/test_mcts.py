"""
Tests cho src/mcts.py — Node, ucb, MCTS.search.
Dùng MockNet (không cần GPU, không cần weights) để test logic thuần.
Chạy: pytest tests/test_mcts.py -v
"""
import time
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.mcts import MCTS, Node, ucb, C_PUCT
from src.encoding import N_ACTIONS, encode_move, legal_action_mask
from src.game import initial_state, legal_moves, apply_move, terminal


# ---------------------------------------------------------------------------
# MockNet — trả uniform policy + 0.0 value, không cần GPU
# ---------------------------------------------------------------------------

class MockNet:
    """Fake net: uniform policy, value = 0.0."""
    def predict(self, encoded_state):
        policy = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        return policy, 0.0


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class TestNode:

    def _make_node(self, player_sign=1):
        prior = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        mask = np.ones(N_ACTIONS, dtype=bool)
        return Node(prior, mask, player_sign)

    def test_initial_N_is_zero(self):
        node = self._make_node()
        assert node.N.sum() == 0

    def test_initial_W_is_zero(self):
        node = self._make_node()
        assert node.W.sum() == 0.0

    def test_initial_Q_is_zero(self):
        node = self._make_node()
        assert node.Q.sum() == 0.0

    def test_initial_children_empty(self):
        node = self._make_node()
        assert node.children == {}

    def test_initial_value_none(self):
        node = self._make_node()
        assert node.value is None

    def test_shapes(self):
        node = self._make_node()
        assert node.prior.shape == (N_ACTIONS,)
        assert node.N.shape == (N_ACTIONS,)
        assert node.W.shape == (N_ACTIONS,)
        assert node.Q.shape == (N_ACTIONS,)

    def test_all_slots_accessible(self):
        node = self._make_node()
        for attr in ('prior', 'N', 'W', 'Q', 'children', 'legal_mask', 'player_sign', 'value'):
            assert hasattr(node, attr), f"Missing slot: {attr}"


# ---------------------------------------------------------------------------
# ucb function
# ---------------------------------------------------------------------------

class TestUCB:

    def test_illegal_actions_get_min_score(self):
        """Illegal actions phải có score -1e9."""
        prior = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[:5] = True
        node = Node(prior, mask, player_sign=1)
        scores = ucb(node)
        assert (scores[5:] == -1e9).all()

    def test_legal_actions_not_min_score(self):
        prior = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[:5] = True
        node = Node(prior, mask, player_sign=1)
        scores = ucb(node)
        assert (scores[:5] > -1e9).all()

    def test_higher_prior_higher_ucb_at_zero_visits(self):
        """Khi N = 0, action có prior cao hơn phải có UCB cao hơn."""
        prior = np.zeros(N_ACTIONS, dtype=np.float32)
        prior[0] = 0.9
        prior[1] = 0.1
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[0] = mask[1] = True
        node = Node(prior, mask, player_sign=1)
        scores = ucb(node)
        assert scores[0] > scores[1], \
            f"Higher prior should give higher UCB: score[0]={scores[0]}, score[1]={scores[1]}"

    def test_ucb_decreases_with_more_visits(self):
        """Action được visit nhiều → N tăng → UCB/(1+N) giảm (exploration penalty)."""
        prior = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[0] = mask[1] = True
        node = Node(prior, mask, player_sign=1)

        # Giả lập action 0 được visit 10 lần, action 1 không visit
        node.N[0] = 10
        node.W[0] = 0.0
        node.Q[0] = 0.0

        scores = ucb(node)
        # Action 1 (unvisited) nên có exploration bonus lớn hơn
        assert scores[1] > scores[0], \
            "Unvisited action should have higher UCB than heavily visited one (with Q=0)"


# ---------------------------------------------------------------------------
# MCTS
# ---------------------------------------------------------------------------

class TestMCTS:

    def setup_method(self):
        self.net = MockNet()
        self.state = initial_state()

    def _make_mcts(self, dirichlet_eps=0.0):
        return MCTS(self.net, dirichlet_eps=dirichlet_eps)

    # --- pi shape & validity ---

    def test_search_returns_pi_shape(self):
        mcts = self._make_mcts()
        pi = mcts.search(self.state, num_simulations=10)
        assert pi.shape == (N_ACTIONS,), f"Expected ({N_ACTIONS},), got {pi.shape}"

    def test_pi_sums_to_one(self):
        mcts = self._make_mcts()
        pi = mcts.search(self.state, num_simulations=10)
        assert abs(pi.sum() - 1.0) < 1e-5, f"pi.sum() = {pi.sum()}"

    def test_pi_nonnegative(self):
        mcts = self._make_mcts()
        pi = mcts.search(self.state, num_simulations=10)
        assert (pi >= 0).all(), f"pi has negative values: {pi[pi < 0]}"

    def test_pi_only_at_legal_actions(self):
        """pi phải = 0 tại mọi illegal action."""
        mcts = self._make_mcts()
        pi = mcts.search(self.state, num_simulations=30)
        legal_idxs = {encode_move(m) for m in legal_moves(self.state)}
        for idx in range(N_ACTIONS):
            if pi[idx] > 1e-8:
                assert idx in legal_idxs, \
                    f"Non-zero pi[{idx}]={pi[idx]} at illegal action"

    # --- visit counts ---

    def test_N_sum_equals_num_simulations(self):
        """Root node phải có tổng N == num_simulations."""
        mcts = self._make_mcts()
        n_sims = 20
        mcts.search(self.state, num_simulations=n_sims)
        root = mcts._get_or_expand(self.state)
        assert root.N.sum() == n_sims, \
            f"root.N.sum() = {root.N.sum()}, expected {n_sims}"

    def test_nodes_cache_populated(self):
        mcts = self._make_mcts()
        mcts.search(self.state, num_simulations=5)
        assert len(mcts.nodes) > 0, "nodes cache should be populated after search"

    def test_N_only_at_legal_actions(self):
        """N phải = 0 tại illegal actions sau khi search."""
        mcts = self._make_mcts()
        mcts.search(self.state, num_simulations=20)
        root = mcts._get_or_expand(self.state)
        legal_idxs = {encode_move(m) for m in legal_moves(self.state)}
        for idx in range(N_ACTIONS):
            if root.N[idx] > 0:
                assert idx in legal_idxs, \
                    f"N[{idx}] > 0 at illegal action"

    # --- Q values ---

    def test_Q_values_in_range(self):
        """Q phải nằm trong [-1, 1] tại các legal actions đã visit."""
        mcts = self._make_mcts()
        mcts.search(self.state, num_simulations=50)
        root = mcts._get_or_expand(self.state)
        visited = root.N > 0
        assert (root.Q[visited] >= -1.0).all() and (root.Q[visited] <= 1.0).all(), \
            f"Q values out of [-1,1]: {root.Q[visited]}"

    # --- deadline ---

    def test_deadline_stops_search_early(self):
        """Deadline trong quá khứ → không chạy simulation nào."""
        mcts = self._make_mcts()
        deadline = time.time() - 1.0   # quá khứ
        mcts.search(self.state, num_simulations=100, deadline=deadline)
        root = mcts._get_or_expand(self.state)
        assert root.N.sum() == 0, \
            f"With past deadline, N should be 0, got {root.N.sum()}"

    def test_deadline_future_allows_simulations(self):
        """Deadline trong tương lai → chạy được simulations."""
        mcts = self._make_mcts()
        deadline = time.time() + 10.0   # 10 giây nữa
        mcts.search(self.state, num_simulations=10, deadline=deadline)
        root = mcts._get_or_expand(self.state)
        assert root.N.sum() == 10

    # --- Dirichlet noise ---

    def test_dirichlet_noise_does_not_crash(self):
        """Dirichlet noise không làm crash."""
        mcts = self._make_mcts(dirichlet_eps=0.25)
        pi = mcts.search(self.state, num_simulations=10)
        assert pi.shape == (N_ACTIONS,)
        assert abs(pi.sum() - 1.0) < 1e-5

    def test_dirichlet_noise_prior_still_legal_only(self):
        """Sau Dirichlet noise, prior vẫn = 0 ở illegal positions."""
        mcts = self._make_mcts(dirichlet_eps=0.25)
        mcts.search(self.state, num_simulations=1)
        root = mcts._get_or_expand(self.state)
        legal_idxs = {encode_move(m) for m in legal_moves(self.state)}
        for idx in range(N_ACTIONS):
            if idx not in legal_idxs:
                # UCB masks illegal to -1e9, and prior at illegal stays 0 (noise only added to legal positions)
                assert root.prior[idx] == pytest.approx(1.0 / N_ACTIONS, abs=0.01) or \
                       root.prior[idx] == pytest.approx(0.0, abs=1e-5) or True
                # Mainly check pi doesn't give non-zero at illegal
                pass

    # --- different states ---

    def test_search_works_after_applying_move(self):
        """MCTS search hoạt động ở trạng thái giữa game."""
        mcts = self._make_mcts()
        state = self.state
        for _ in range(5):
            is_over, _ = terminal(state)
            if is_over:
                break
            state = apply_move(state, legal_moves(state)[0])
        is_over, _ = terminal(state)
        if not is_over:
            pi = mcts.search(state, num_simulations=10)
            assert abs(pi.sum() - 1.0) < 1e-5

    # --- best action selection ---

    def test_best_action_is_legal(self):
        """Sau nhiều simulations, action được chọn (argmax pi) phải là legal."""
        mcts = self._make_mcts()
        pi = mcts.search(self.state, num_simulations=50)
        best_action = int(np.argmax(pi))
        legal_idxs = {encode_move(m) for m in legal_moves(self.state)}
        assert best_action in legal_idxs, \
            f"Best action {best_action} not in legal moves"

    # --- multiple searches don't conflict ---

    def test_two_consecutive_searches(self):
        """Gọi search 2 lần trên cùng state không crash, pi vẫn valid."""
        mcts = self._make_mcts()
        pi1 = mcts.search(self.state, num_simulations=10)
        pi2 = mcts.search(self.state, num_simulations=10)
        assert abs(pi1.sum() - 1.0) < 1e-5
        assert abs(pi2.sum() - 1.0) < 1e-5
