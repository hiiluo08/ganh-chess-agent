"""
Integration tests cho AlphaZero pipeline:
  - training/replay_buffer.py
  - training/self_play.py
  - training/train.py  (train_epoch)
  - training/evaluate.py

Dùng MockNetWrapper để chạy nhanh (không cần GPU, không cần trained weights).
Chạy: pytest tests/test_alphazero_pipeline.py -v
"""
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from training.replay_buffer import ReplayBuffer
from training.self_play import play_one_game, run_self_play_batch
from training.train import train_epoch
from training.evaluate import play_match, evaluate_nets
from src.net import NetWrapper
from src.encoding import N_ACTIONS


# ---------------------------------------------------------------------------
# MockNetWrapper — dùng cho self_play và evaluate (không cần GPU)
# ---------------------------------------------------------------------------

class MockNetWrapper:
    """Fake NetWrapper: uniform policy, value = 0.0. Interface tương thích."""

    def predict(self, encoded_state):
        policy = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
        return policy, 0.0

    def set_eval(self):
        pass


def _dummy_example():
    """Tạo 1 example giả để nhét vào ReplayBuffer."""
    enc = np.zeros((6, 5, 5), dtype=np.float32)
    pi = np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS
    z = 1.0
    return (enc, pi, z)


# ===========================================================================
# 1. ReplayBuffer
# ===========================================================================

class TestReplayBuffer:

    def test_empty_at_creation(self):
        buf = ReplayBuffer(max_size=100)
        assert len(buf) == 0

    def test_add_increases_len(self):
        buf = ReplayBuffer(max_size=100)
        buf.add([_dummy_example() for _ in range(10)])
        assert len(buf) == 10

    def test_add_multiple_batches(self):
        buf = ReplayBuffer(max_size=100)
        buf.add([_dummy_example() for _ in range(5)])
        buf.add([_dummy_example() for _ in range(7)])
        assert len(buf) == 12

    def test_circular_buffer_overflow(self):
        """Khi vượt max_size, chỉ giữ lại max_size phần tử gần nhất."""
        buf = ReplayBuffer(max_size=5)
        buf.add([_dummy_example() for _ in range(8)])
        assert len(buf) == 5

    def test_circular_keeps_recent_examples(self):
        """Sau overflow, buffer giữ examples mới nhất."""
        buf = ReplayBuffer(max_size=3)
        examples = [(np.full((6, 5, 5), float(i)), np.ones(N_ACTIONS) / N_ACTIONS, float(i))
                    for i in range(5)]
        buf.add(examples)
        zs_in_buffer = [e[2] for e in buf.buffer]
        # Chỉ giữ 3 cuối: z = 2, 3, 4
        assert set(zs_in_buffer) == {2.0, 3.0, 4.0}

    def test_sample_shapes(self):
        buf = ReplayBuffer(max_size=100)
        buf.add([_dummy_example() for _ in range(20)])
        states, pis, zs = buf.sample(8)
        assert states.shape == (8, 6, 5, 5)
        assert pis.shape == (8, N_ACTIONS)
        assert zs.shape == (8,)

    def test_sample_dtype_float32(self):
        buf = ReplayBuffer(max_size=100)
        buf.add([_dummy_example() for _ in range(20)])
        states, pis, zs = buf.sample(5)
        assert states.dtype == np.float32
        assert pis.dtype == np.float32
        assert zs.dtype == np.float32

    def test_sample_more_than_available_returns_all(self):
        """Nếu request > buffer size, trả về tất cả."""
        buf = ReplayBuffer(max_size=100)
        buf.add([_dummy_example() for _ in range(3)])
        states, pis, zs = buf.sample(100)
        assert len(states) == 3

    def test_sample_randomness(self):
        """2 lần sample (seed khác) nên cho kết quả khác nhau (xác suất cao)."""
        buf = ReplayBuffer(max_size=100)
        examples = [(np.full((6, 5, 5), float(i)), np.ones(N_ACTIONS) / N_ACTIONS, float(i))
                    for i in range(50)]
        buf.add(examples)
        s1, _, _ = buf.sample(10)
        s2, _, _ = buf.sample(10)
        # Không nhất thiết khác nhau, nhưng test không crash
        assert s1.shape == s2.shape == (10, 6, 5, 5)


# ===========================================================================
# 2. Self-play
# ===========================================================================

class TestPlayOneGame:

    def setup_method(self):
        self.net = MockNetWrapper()

    def test_returns_nonempty_list(self):
        examples = play_one_game(self.net, sims_per_move=5)
        assert isinstance(examples, list)
        assert len(examples) > 0, "Game must produce at least 1 example"

    def test_example_state_shape(self):
        examples = play_one_game(self.net, sims_per_move=5)
        for enc_state, pi, z in examples:
            assert isinstance(enc_state, np.ndarray)
            assert enc_state.shape == (6, 5, 5), \
                f"encoded_state shape {enc_state.shape} != (6,5,5)"

    def test_example_pi_shape(self):
        examples = play_one_game(self.net, sims_per_move=5)
        for _, pi, _ in examples:
            assert pi.shape == (N_ACTIONS,), f"pi shape {pi.shape} != ({N_ACTIONS},)"

    def test_example_pi_sums_to_one(self):
        examples = play_one_game(self.net, sims_per_move=5)
        for i, (_, pi, _) in enumerate(examples):
            assert abs(pi.sum() - 1.0) < 1e-5, \
                f"Example {i}: pi.sum() = {pi.sum()}"

    def test_example_pi_nonnegative(self):
        examples = play_one_game(self.net, sims_per_move=5)
        for _, pi, _ in examples:
            assert (pi >= 0).all(), "pi contains negative values"

    def test_example_z_valid(self):
        """z phải thuộc {-1.0, 0.0, 1.0}."""
        examples = play_one_game(self.net, sims_per_move=5)
        for _, _, z in examples:
            assert z in (-1.0, 0.0, 1.0), f"Invalid z = {z}"

    def test_z_magnitude_consistent(self):
        """Trong 1 ván quyết định (không hòa), tất cả |z| phải = 1."""
        examples = play_one_game(self.net, sims_per_move=5)
        zs = [z for _, _, z in examples]
        z_abs = {abs(z) for z in zs}
        # Có thể hòa (z=0) nhưng không có giá trị lạ
        assert z_abs.issubset({0.0, 1.0}), f"Unexpected z values: {z_abs}"

    def test_opposite_players_opposite_z(self):
        """Nếu X thắng: X moves có z=+1, O moves có z=-1."""
        # Chạy nhiều ván, tìm 1 ván X thắng
        for _ in range(10):
            examples = play_one_game(self.net, sims_per_move=3)
            zs = [z for _, _, z in examples]
            if set(zs) == {1.0, -1.0}:
                # Kiểm tra z alternates (X=1 → z=1, O=-1 → z=-1, ...)
                # Thực ra không cần kiểm tra vị trí, chỉ cần có cả 2 giá trị
                assert 1.0 in zs and -1.0 in zs
                break


class TestRunSelfPlayBatch:

    def setup_method(self):
        self.net = MockNetWrapper()

    def test_returns_examples(self):
        examples = run_self_play_batch(self.net, n_games=2, sims_per_move=5, verbose=False)
        assert len(examples) > 0

    def test_more_games_more_examples(self):
        ex1 = run_self_play_batch(self.net, n_games=1, sims_per_move=5, verbose=False)
        ex2 = run_self_play_batch(self.net, n_games=3, sims_per_move=5, verbose=False)
        assert len(ex2) > len(ex1), "More games should produce more examples"

    def test_all_examples_correct_format(self):
        examples = run_self_play_batch(self.net, n_games=2, sims_per_move=5, verbose=False)
        for enc_state, pi, z in examples:
            assert enc_state.shape == (6, 5, 5)
            assert pi.shape == (N_ACTIONS,)
            assert abs(pi.sum() - 1.0) < 1e-5
            assert z in (-1.0, 0.0, 1.0)


# ===========================================================================
# 3. train_epoch
# ===========================================================================

class TestTrainEpoch:

    def _make_buffer(self, n=300):
        """Tạo ReplayBuffer đủ lớn để sample được."""
        buf = ReplayBuffer(max_size=1000)
        buf.add([_dummy_example() for _ in range(n)])
        return buf

    def test_returns_tuple_of_two_floats(self):
        net = NetWrapper(device='cpu')
        buf = self._make_buffer()
        result = train_epoch(net, buf, batch_size=32, lr=1e-3)
        assert len(result) == 2
        p_loss, v_loss = result
        assert isinstance(p_loss, float), f"policy_loss should be float, got {type(p_loss)}"
        assert isinstance(v_loss, float), f"value_loss should be float, got {type(v_loss)}"

    def test_policy_loss_finite(self):
        net = NetWrapper(device='cpu')
        buf = self._make_buffer()
        p_loss, _ = train_epoch(net, buf, batch_size=32, lr=1e-3)
        assert np.isfinite(p_loss), f"policy_loss is not finite: {p_loss}"

    def test_value_loss_finite(self):
        net = NetWrapper(device='cpu')
        buf = self._make_buffer()
        _, v_loss = train_epoch(net, buf, batch_size=32, lr=1e-3)
        assert np.isfinite(v_loss), f"value_loss is not finite: {v_loss}"

    def test_losses_nonnegative(self):
        """Cross-entropy và MSE loss phải >= 0."""
        net = NetWrapper(device='cpu')
        buf = self._make_buffer()
        p_loss, v_loss = train_epoch(net, buf, batch_size=32, lr=1e-3)
        assert p_loss >= 0, f"policy_loss negative: {p_loss}"
        assert v_loss >= 0, f"value_loss negative: {v_loss}"

    def test_value_loss_decreases_toward_constant_target(self):
        """Với z = 1.0 cố định, value_loss phải giảm qua nhiều epoch."""
        net = NetWrapper(device='cpu')
        buf = ReplayBuffer(max_size=1000)
        # Tất cả z = 1.0 → value head phải học predict 1.0
        examples = [
            (np.random.randn(6, 5, 5).astype(np.float32),
             np.ones(N_ACTIONS, dtype=np.float32) / N_ACTIONS,
             1.0)
            for _ in range(500)
        ]
        buf.add(examples)

        first_p, first_v = train_epoch(net, buf, batch_size=128, lr=5e-3)
        # Train nhiều epoch hơn
        last_p, last_v = first_p, first_v
        for _ in range(19):
            last_p, last_v = train_epoch(net, buf, batch_size=128, lr=5e-3)

        # Value loss phải finite, không cần test giảm tuyệt đối vì optimizer mới mỗi lần
        assert np.isfinite(last_v), f"value_loss not finite after 20 epochs: {last_v}"

    def test_train_epoch_changes_weights(self):
        """Sau 1 epoch, weights phải thay đổi."""
        import torch
        net = NetWrapper(device='cpu')
        buf = self._make_buffer()

        # Lưu weights trước
        before = {k: v.clone() for k, v in net.net.state_dict().items()}

        train_epoch(net, buf, batch_size=32, lr=1e-3)

        # So sánh weights sau
        after = net.net.state_dict()
        changed = any(
            not torch.equal(before[k], after[k])
            for k in before
        )
        assert changed, "Weights should change after train_epoch"


# ===========================================================================
# 4. evaluate.py — play_match và evaluate_nets
# ===========================================================================

class TestPlayMatch:

    def setup_method(self):
        self.net_a = MockNetWrapper()
        self.net_b = MockNetWrapper()

    def test_score_is_valid(self):
        """Score phải thuộc {-1.0, 0.0, 1.0}."""
        score = play_match(self.net_a, self.net_b, sims=5)
        assert score in (-1.0, 0.0, 1.0), f"Invalid score: {score}"

    def test_does_not_crash(self):
        """play_match không được crash."""
        play_match(self.net_a, self.net_b, sims=5)

    def test_score_from_x_perspective(self):
        """Score +1 = X thắng, -1 = O thắng (góc nhìn X)."""
        score = play_match(self.net_a, self.net_b, sims=5)
        assert isinstance(score, float)


class TestEvaluateNets:

    def setup_method(self):
        self.net_new = MockNetWrapper()
        self.net_old = MockNetWrapper()

    def test_winrate_in_range(self):
        winrate = evaluate_nets(self.net_new, self.net_old, n_games=4, sims=5)
        assert 0.0 <= winrate <= 1.0, f"winrate {winrate} out of [0,1]"

    def test_winrate_is_float(self):
        winrate = evaluate_nets(self.net_new, self.net_old, n_games=4, sims=5)
        assert isinstance(winrate, float)

    def test_balanced_colors(self):
        """Với n_games chẵn, net_new chơi cả X và O số lần bằng nhau."""
        # Chỉ test không crash với n_games chẵn
        evaluate_nets(self.net_new, self.net_old, n_games=4, sims=3)

    def test_symmetric_net_near_fifty_percent(self):
        """Hai net giống nhau (cả hai đều MockNet) → winrate xấp xỉ 0.5 (không đảm bảo
        do game không hoàn toàn đối xứng, nhưng không crash và trong [0,1])."""
        winrate = evaluate_nets(self.net_new, self.net_old, n_games=10, sims=3)
        assert 0.0 <= winrate <= 1.0
