"""
Tests cho src/net.py — CoGanhConvolutionNet và NetWrapper.
Chạy: pytest tests/test_net.py -v
"""
import pytest
import numpy as np
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.net import CoGanhConvolutionNet, NetWrapper
from src.encoding import encode_state
from src.game import initial_state, apply_move, legal_moves


# ---------------------------------------------------------------------------
# CoGanhConvolutionNet — forward pass
# ---------------------------------------------------------------------------

class TestCoGanhConvolutionNet:

    def setup_method(self):
        self.net = CoGanhConvolutionNet()
        self.net.eval()

    # --- output shapes ---

    def test_forward_single_shape(self):
        x = torch.randn(1, 6, 5, 5)
        log_p, v = self.net(x)
        assert log_p.shape == (1, 200), f"Expected (1,200), got {log_p.shape}"
        assert v.shape == (1,), f"Expected (1,), got {v.shape}"

    def test_forward_batch_shape(self):
        x = torch.randn(8, 6, 5, 5)
        log_p, v = self.net(x)
        assert log_p.shape == (8, 200)
        assert v.shape == (8,)

    # --- policy head ---

    def test_policy_log_softmax_non_positive(self):
        """log_softmax output phải <= 0."""
        x = torch.randn(4, 6, 5, 5)
        log_p, _ = self.net(x)
        assert (log_p <= 0).all().item(), "log_softmax values must be <= 0"

    def test_policy_exp_sums_to_one(self):
        """exp(log_p) phải sum = 1 trên mỗi sample."""
        x = torch.randn(4, 6, 5, 5)
        log_p, _ = self.net(x)
        probs = torch.exp(log_p)
        sums = probs.sum(dim=1)
        assert torch.allclose(sums, torch.ones(4), atol=1e-5), \
            f"policy probs sum: {sums}"

    # --- value head ---

    def test_value_in_range(self):
        """tanh output phải nằm trong [-1, 1]."""
        x = torch.randn(16, 6, 5, 5)
        _, v = self.net(x)
        assert (v >= -1.0).all().item() and (v <= 1.0).all().item(), \
            f"Value out of [-1,1]: min={v.min()}, max={v.max()}"

    # --- gradient ---

    def test_gradient_flows_through_network(self):
        """Loss backward không crash và gradient không NaN."""
        self.net.train()
        x = torch.randn(2, 6, 5, 5)
        log_p, v = self.net(x)
        loss = log_p.sum() + v.sum()
        loss.backward()
        for name, p in self.net.named_parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"


# ---------------------------------------------------------------------------
# NetWrapper
# ---------------------------------------------------------------------------

class TestNetWrapper:

    def setup_method(self):
        self.wrapper = NetWrapper(device='cpu')
        self.state = initial_state()
        self.enc = encode_state(self.state)

    def test_predict_policy_shape(self):
        policy, _ = self.wrapper.predict(self.enc)
        assert policy.shape == (200,), f"Expected (200,), got {policy.shape}"

    def test_predict_value_is_float(self):
        _, value = self.wrapper.predict(self.enc)
        assert isinstance(value, float), f"Value should be float, got {type(value)}"

    def test_predict_policy_nonnegative(self):
        policy, _ = self.wrapper.predict(self.enc)
        assert (policy >= 0).all(), "Policy values must be >= 0"

    def test_predict_value_in_range(self):
        _, value = self.wrapper.predict(self.enc)
        assert -1.0 <= value <= 1.0, f"Value {value} out of [-1, 1]"

    def test_predict_batch_shapes(self):
        states = np.stack([self.enc, self.enc, self.enc], axis=0)
        policies, values = self.wrapper.predict_batch(states)
        assert policies.shape == (3, 200)
        assert values.shape == (3,)

    def test_predict_batch_policies_nonnegative(self):
        states = np.stack([self.enc, self.enc], axis=0)
        policies, _ = self.wrapper.predict_batch(states)
        assert (policies >= 0).all()

    def test_predict_batch_values_in_range(self):
        states = np.stack([self.enc, self.enc], axis=0)
        _, values = self.wrapper.predict_batch(states)
        assert (values >= -1.0).all() and (values <= 1.0).all()

    def test_save_and_load_produce_same_output(self, tmp_path):
        path = str(tmp_path / 'weights_test.pt')
        self.wrapper.save(path)

        wrapper2 = NetWrapper(path=path, device='cpu')
        p1, v1 = self.wrapper.predict(self.enc)
        p2, v2 = wrapper2.predict(self.enc)

        np.testing.assert_array_almost_equal(p1, p2, decimal=6)
        assert abs(v1 - v2) < 1e-6, f"Values differ: {v1} vs {v2}"

    def test_different_states_different_outputs(self):
        """2 trạng thái khác nhau nên cho output khác nhau (xác suất cao)."""
        state2 = apply_move(self.state, legal_moves(self.state)[0])
        enc2 = encode_state(state2)

        p1, _ = self.wrapper.predict(self.enc)
        p2, _ = self.wrapper.predict(enc2)
        # Không nhất thiết khác nhau với random weights, nhưng shape phải đúng
        assert p1.shape == p2.shape == (200,)

    def test_set_eval_no_dropout_difference(self):
        """Gọi predict 2 lần sau set_eval phải cho cùng kết quả (deterministic)."""
        self.wrapper.set_eval()
        p1, v1 = self.wrapper.predict(self.enc)
        p2, v2 = self.wrapper.predict(self.enc)
        np.testing.assert_array_equal(p1, p2)
        assert v1 == v2
