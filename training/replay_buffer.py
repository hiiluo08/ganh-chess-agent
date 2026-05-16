import random
import numpy as np


class ReplayBuffer:
    """
    Circular buffer lưu trữ training examples từ self-play.
    Khi đầy, xóa các example cũ nhất.

    Mỗi example là tuple (encoded_state, pi, z):
        encoded_state: np.ndarray (6,5,5)
        pi:            np.ndarray (200,) — MCTS policy target
        z:             float — outcome target cho value head
    """

    def __init__(self, max_size=50_000):
        self.max_size = max_size
        self.buffer = []

    def add(self, examples):
        """Thêm list examples, cắt bớt nếu vượt max_size."""
        self.buffer.extend(examples)
        if len(self.buffer) > self.max_size:
            self.buffer = self.buffer[-self.max_size:]

    def sample(self, batch_size):
        """
        Sample ngẫu nhiên batch_size examples.

        Output: (states, pis, zs) — mỗi cái là np.ndarray
            states: (B, 6, 5, 5) float32
            pis:    (B, 200)     float32
            zs:     (B,)         float32
        """
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = np.array([e[0] for e in batch], dtype=np.float32)
        pis    = np.array([e[1] for e in batch], dtype=np.float32)
        zs     = np.array([e[2] for e in batch], dtype=np.float32)
        return states, pis, zs

    def save(self, path):
        """Lưu buffer ra file .npz để resume training."""
        if not self.buffer:
            return
        states = np.array([e[0] for e in self.buffer], dtype=np.float32)
        pis    = np.array([e[1] for e in self.buffer], dtype=np.float32)
        zs     = np.array([e[2] for e in self.buffer], dtype=np.float32)
        np.savez_compressed(path, states=states, pis=pis, zs=zs)

    def load(self, path):
        """Load buffer từ file .npz (ghi đè buffer hiện tại)."""
        data = np.load(path)
        self.buffer = list(zip(data['states'], data['pis'], data['zs'].tolist()))
        if len(self.buffer) > self.max_size:
            self.buffer = self.buffer[-self.max_size:]

    def __len__(self):
        return len(self.buffer)
