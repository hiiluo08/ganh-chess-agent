import time
import math
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.game import MutableGame, terminal, initial_state, zobrist_hash
from src.encoding import encode_state, N_ACTIONS, legal_action_mask, decode_move, encode_move

C_PUCT = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPS = 0.25

class Node:
    __slots__ = ('prior', 'N', 'W', 'Q', 'children', 'legal_mask', 'player_sign', 'value')

    def __init__(self, prior, legal_mask, player_sign):
        self.prior = prior          # ndarray(200, )
        self.N = np.zeros(200, dtype=np.int32)
        self.W = np.zeros(200, dtype=np.float32)
        self.Q = np.zeros(200, dtype=np.float32)
        self.children = {}          # action_idx -> node
        self.legal_mask = legal_mask
        self.player_sign = player_sign
        self.value = None

def ucb(node, c_puct=C_PUCT):
    total_N = node.N.sum()
    # UCB_score = Q(s, a) + c * P(s, a) * căn(N + 1) / (1 + n)
    score = node.Q + c_puct * node.prior * math.sqrt(total_N + 1) / (1 + node.N)
    score[~node.legal_mask] = -1e9
    return score

class MCTS:
    def __init__(self, net, c_puct=C_PUCT, dirichlet_eps=0.0):
        self.net = net 
        self.c_puct = c_puct
        self.dir_eps = dirichlet_eps
        self.nodes = {} # state_hash -> node

    def search(self, state, num_simulations, deadline=None):
        root = self._get_or_expand(state)

        if self.dir_eps > 0:
            noise = np.random.dirichlet([DIRICHLET_ALPHA] * root.legal_mask.sum())
            root.prior[root.legal_mask] = (1 - self.dir_eps) * root.prior[root.legal_mask] + self.dir_eps * noise
        
        for sim in range(num_simulations):
            if deadline and time.time() > deadline:
                break
            self._simulate(state, root)
        return self._pi_from_visits(root)

    def _simulate(self, state, node, path=None):
        path = path or []
        game = MutableGame(state)

        while True:
            is_over, score = game.terminal()
            if is_over:
                value = score
                break

            # Select
            scores = ucb(node, self.c_puct)
            a = int(np.argmax(scores))
            mv = decode_move(a)
            player_now = game.get_current_player()
            undo = game.push(mv)
            path.append((node, a, player_now))

            if a in node.children:
                node = node.children[a]
            else:
                # Expand leaf
                child = self._expand(game.get_state())
                node.children[a] = child
                value = child.value * child.player_sign # Stored during expansion
                break
        
        # BACKUP
        for parent_node, action_idx, player_at_parent in reversed(path):
            v = value if player_at_parent == 1 else -value
            parent_node.N[action_idx] += 1
            parent_node.W[action_idx] += v
            parent_node.Q[action_idx] = parent_node.W[action_idx] / parent_node.N[action_idx]

    def _expand(self, state):
        policy, value = self.net.predict(encode_state(state))
        mask = legal_action_mask(state)
        policy = policy * mask
        if policy.sum() > 0:
            policy /= policy.sum()
        else:
            if mask.sum() > 0:
                policy[mask] = 1.0 / mask.sum()
        node = Node(policy, mask, state[1])
        node.value = value
        return node
    
    def _pi_from_visits(self, node, temperature=1.0):
        if temperature == 0:
            pi = np.zeros(N_ACTIONS)
            pi[np.argmax(node.N)] = 1.0
            return pi
        counts = node.N ** (1/temperature)
        total = counts.sum()
        if total == 0:
            # No simulations ran (e.g. deadline in the past) — fall back to prior
            pi = node.prior.copy()
            pi_sum = pi.sum()
            return pi / pi_sum if pi_sum > 0 else pi
        return counts / total

    def _get_or_expand(self, state):
        h = zobrist_hash(state)
        if h not in self.nodes:
            self.nodes[h] = self._expand(state)
        return self.nodes[h]
