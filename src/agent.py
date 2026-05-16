from src.game import initial_state, legal_moves, apply_move, terminal
from src.minimax import MinimaxAgent
import random

class RandomAgent:
    def choose(self, state, remain_time=99):
        moves = legal_moves(state)
        return random.choice(moves) if moves else None
    
class MinimaxAgentWrapper:
    def __init__(self):
        self.agent = MinimaxAgent()

    def choose(self, state, remain_time=99):
        return self.agent.choose(state, remain_time)