import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channel):
        super().__init__()
        self.conv1 = nn.Conv2d(channel, channel, 3, padding=1, bias=False)
        self.batchnorm1 = nn.BatchNorm2d(channel)
        self.conv2 = nn.Conv2d(channel, channel, 3, padding=1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(channel)

    def forward(self, x):
        r = F.relu(self.batchnorm1(self.conv1(x)))
        r = self.batchnorm2(self.conv2(r))
        return F.relu(r + x)

class CoGanhConvolutionNet(nn.Module):
    def __init__(self, in_planes=6, n_actions=200, channels=64, n_blocks=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_planes, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU()
        )
        self.res = nn.Sequential(*[ResidualBlock(channels) for _ in range(n_blocks)])

        # Policy head: "nên đi nước nào?"
        self.p_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * 5 * 5, n_actions)

        # Value head: "vị trí này ai đang thắng?"
        self.v_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(25, 64)
        self.v_fc2 = nn.Linear(64, 1)

    def forward(self, x):
        h = self.res(self.stem(x))

        # Policy head
        p = F.relu(self.p_bn(self.p_conv(h)))   # (batch, 2, 5, 5)
        p = p.flatten(1)                          # (batch, 50)
        p = F.log_softmax(self.p_fc(p), dim=1)   # (batch, 200) log-probs

        # Value head
        v = F.relu(self.v_bn(self.v_conv(h)))    # (batch, 1, 5, 5)
        v = v.flatten(1)                          # (batch, 25)
        v = F.relu(self.v_fc1(v))                # (batch, 64)
        v = torch.tanh(self.v_fc2(v))            # (batch, 1) ∈ [-1, +1]

        return p, v.squeeze(-1)                   # (batch, 200), (batch,)

class NetWrapper:
    """Bọc CoGanhConvolutionNet: load weights, chuyển state → tensor, gọi forward."""

    def __init__(self, path=None, device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.net = CoGanhConvolutionNet().to(self.device)
        if path is not None:
            self.load(path)
        self.net.eval()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path):
        torch.save(self.net.state_dict(), path)

    def load(self, path):
        self.net.load_state_dict(
            torch.load(path, map_location=self.device)
        )
        self.net.eval()

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def _to_tensor(self, encoded_state):
        """encoded_state: np.ndarray (6,5,5) float32 từ encode_state()."""
        import numpy as np
        t = torch.from_numpy(np.asarray(encoded_state, dtype=np.float32))
        return t.unsqueeze(0).to(self.device)   # (1, 6, 5, 5)

    def predict(self, encoded_state):
        """
        Nhận 1 trạng thái đã encode.
        Trả về (policy: np.ndarray shape (200,), value: float).
        policy là xác suất (softmax, không phải log), đã mask illegal về 0.
        """
        import numpy as np
        with torch.no_grad():
            x = self._to_tensor(encoded_state)
            log_p, v = self.net(x)
            policy = torch.exp(log_p).squeeze(0).cpu().numpy()  # (200,)
            value  = float(v.squeeze(0).cpu().item())
        return policy, value

    def predict_batch(self, encoded_states):
        """
        Nhận list/array các trạng thái đã encode, shape (N, 6, 5, 5).
        Trả về (policies: np.ndarray (N,200), values: np.ndarray (N,)).
        """
        import numpy as np
        x = torch.from_numpy(
            np.asarray(encoded_states, dtype=np.float32)
        ).to(self.device)
        with torch.no_grad():
            log_p, v = self.net(x)
            policies = torch.exp(log_p).cpu().numpy()
            values   = v.cpu().numpy()
        return policies, values

    def set_train(self):
        self.net.train()

    def set_eval(self):
        self.net.eval()

    def parameters(self):
        return self.net.parameters()
