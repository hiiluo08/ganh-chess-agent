"""
Test Phase 1 — Agent của chúng ta đấu với agent ngẫu nhiên của thầy.

Mục tiêu:
  - Phase 1 (60% điểm): thắng 10/10 ván vs agent ngẫu nhiên.
  - Target thực tế trong test này: 100% (20/20 ván, cân bằng cả X lẫn O).

Yêu cầu trước khi chạy:
  - NN tests: checkpoints/best.pt phải tồn tại (chạy training/train.py trước).
  - Minimax tests: chạy được ngay (không cần weights).

Chạy:
  pytest tests/test_phase1_random.py -v -s                      # tất cả
  pytest tests/test_phase1_random.py -v -s -m "not slow"        # chỉ tests nhanh
  pytest tests/test_phase1_random.py::TestNNAgentVsRandom -v -s # chỉ NN tests
"""
import time
import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# --- Agent của thầy ---
from a2_260408 import npc_move, act_moves, get_valid_moves, init_board, copy_board

# --- Engine của chúng ta ---
from src.game import legal_moves as engine_legal_moves
from src.mcts import MCTS
from src.encoding import encode_state, decode_move, legal_action_mask
from src.net import NetWrapper

try:
    from src.minimax import MinimaxAgent
    MINIMAX_AVAILABLE = True
except Exception:
    MINIMAX_AVAILABLE = False

BEST_WEIGHTS = os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'best.pt')
WEIGHTS_EXIST = os.path.exists(BEST_WEIGHTS)

SKIP_NO_WEIGHTS = pytest.mark.skipif(
    not WEIGHTS_EXIST,
    reason=f"checkpoints/best.pt không tồn tại — chạy training/train.py trước."
)
SKIP_NO_MINIMAX = pytest.mark.skipif(
    not MINIMAX_AVAILABLE,
    reason="src/minimax.py chưa implement MinimaxAgent."
)


# ===========================================================================
# Helpers dùng chung
# ===========================================================================

def board_to_state(board, player, mo, move_count):
    """Convert board list-of-lists + mo list → immutable state tuple."""
    board_tuple = tuple(tuple(row) for row in board)
    mo_frozenset = frozenset(tuple(m) for m in mo) if mo else frozenset()
    return (board_tuple, player, mo_frozenset, move_count)


def run_one_game(agent_fn, agent_as, sims=50, time_limit=3.2):
    """
    Chạy 1 ván đấu: agent_fn vs npc_move (agent ngẫu nhiên của thầy).

    agent_fn(board, player, mo, move_count) -> move
    agent_as: 1 = agent chơi X (đi trước), -1 = agent chơi O.

    Trả về:
        +1.0  : X thắng
        -1.0  : O thắng
        0.0   : Hòa (>100 nước, đếm quân = 8)
        "TLE" : agent vượt quá time_limit (tính là thua)
        "INVALID": agent trả về nước đi sai (tính là thua)
    """
    board = init_board()
    player = 1     # X đi trước
    mo = []
    move_count = 0

    for _ in range(100):
        # Kiểm tra hết nước đi
        valid = get_valid_moves(board, player)
        if len(valid) == 0:
            return 1.0 if player == -1 else -1.0   # current player thua

        if player == agent_as:
            t0 = time.time()
            chose_move = agent_fn(board, player, mo, move_count)
            elapsed = time.time() - t0
            if elapsed > time_limit:
                return "TLE"
            if chose_move is None:
                return "INVALID"
            # Kiểm tra ràng buộc mở
            if len(mo) > 0 and chose_move not in mo:
                return "INVALID"
            if chose_move not in valid:
                return "INVALID"
        else:
            chose_move = npc_move(board, player, mo if mo else [])
            if chose_move is None:
                return 1.0 if player == -1 else -1.0

        mo = act_moves(chose_move, player, board)
        player = -player
        move_count += 1

    # Hết 100 nước — đếm quân
    x_count = sum(board[i][j] == 1 for i in range(5) for j in range(5))
    if x_count > 8:
        return 1.0
    elif x_count < 8:
        return -1.0
    else:
        return 0.0


def make_nn_agent_fn(net, sims=50):
    """
    Tạo hàm agent cho NN.
    Tạo MCTS mới mỗi lần gọi make_nn_agent_fn để tránh cache xuyên game.
    """
    mcts = MCTS(net, dirichlet_eps=0.0)

    def agent_fn(board, player, mo, move_count):
        state = board_to_state(board, player, mo, move_count)
        pi = mcts.search(state, num_simulations=sims)
        action = int(np.argmax(pi))
        mv = decode_move(action)
        legal = engine_legal_moves(state)
        if not legal:
            return None
        if mv is None or mv not in legal:
            return legal[0]
        return mv

    return agent_fn


def make_minimax_agent_fn(agent):
    """Tạo hàm agent cho Minimax."""
    def agent_fn(board, player, mo, move_count):
        state = board_to_state(board, player, mo, move_count)
        return agent.choose(state, remain_time=99.0)
    return agent_fn


def agent_wins(result, agent_as):
    """True nếu agent thắng dựa trên result và màu agent chơi."""
    if result == "TLE" or result == "INVALID":
        return False
    if agent_as == 1:
        return result == 1.0
    else:
        return result == -1.0


def run_tournament(agent_fn_factory, n_games, sims=50, time_limit=3.2):
    """
    Chạy tournament n_games ván cân bằng màu.
    agent_fn_factory() trả về một agent_fn mới (MCTS mới) cho mỗi ván.

    Trả về dict:
        wins, losses, draws, tles, invalids, winrate, results_list
    """
    assert n_games % 2 == 0, "n_games phải chẵn để cân bằng X/O"
    wins = losses = draws = tles = invalids = 0
    results = []

    for g in range(n_games):
        agent_as = 1 if g % 2 == 0 else -1
        agent_fn = agent_fn_factory()
        result = run_one_game(agent_fn, agent_as, sims=sims, time_limit=time_limit)
        results.append((agent_as, result))

        if result == "TLE":
            tles += 1
            losses += 1
        elif result == "INVALID":
            invalids += 1
            losses += 1
        elif agent_wins(result, agent_as):
            wins += 1
        elif result == 0.0:
            draws += 1
        else:
            losses += 1

    return dict(
        wins=wins, losses=losses, draws=draws,
        tles=tles, invalids=invalids,
        winrate=wins / n_games,
        results=results,
    )


# ===========================================================================
# 1. Move contract — không cần weights, chỉ test format nước đi
# ===========================================================================

class TestMoveContract:
    """Kiểm tra agent trả về nước đi đúng format, không crash, không vi phạm luật."""

    def test_nn_random_weights_returns_valid_move(self):
        """NN với random weights (chưa train) vẫn phải trả move hợp lệ."""
        net = NetWrapper(device='cpu')   # random weights
        agent_fn = make_nn_agent_fn(net, sims=5)
        board = init_board()
        result = agent_fn(board, 1, [], 0)
        valid = get_valid_moves(board, 1)
        assert result in valid, f"Move {result} not in valid moves {valid}"

    def test_nn_move_as_O_returns_valid(self):
        net = NetWrapper(device='cpu')
        agent_fn = make_nn_agent_fn(net, sims=5)
        board = init_board()
        result = agent_fn(board, -1, [], 0)
        valid = get_valid_moves(board, -1)
        assert result in valid

    def test_nn_move_respects_mo_constraint(self):
        """Khi có ràng buộc mở, agent phải chọn nước trong mo."""
        net = NetWrapper(device='cpu')
        agent_fn = make_nn_agent_fn(net, sims=5)
        board = init_board()
        # Lấy 1 nước hợp lệ để tạo mo giả
        valid = get_valid_moves(board, 1)
        if len(valid) >= 2:
            fake_mo = [valid[0]]   # ép agent chỉ được đi valid[0]
            result = agent_fn(board, 1, fake_mo, 0)
            assert result in fake_mo, \
                f"Agent ignored mo constraint: chose {result}, mo={fake_mo}"

    def test_nn_move_returns_tuple_of_tuples(self):
        """Move phải là ((row, col), (row, col))."""
        net = NetWrapper(device='cpu')
        agent_fn = make_nn_agent_fn(net, sims=5)
        board = init_board()
        mv = agent_fn(board, 1, [], 0)
        assert mv is not None
        assert len(mv) == 2
        start, end = mv
        assert len(start) == 2 and len(end) == 2
        assert all(0 <= x < 5 for x in start)
        assert all(0 <= x < 5 for x in end)

    @SKIP_NO_MINIMAX
    def test_minimax_returns_valid_move(self):
        agent = MinimaxAgent(max_time=1.0)
        agent_fn = make_minimax_agent_fn(agent)
        board = init_board()
        result = agent_fn(board, 1, [], 0)
        valid = get_valid_moves(board, 1)
        assert result in valid

    @SKIP_NO_MINIMAX
    def test_minimax_respects_mo_constraint(self):
        agent = MinimaxAgent(max_time=1.0)
        agent_fn = make_minimax_agent_fn(agent)
        board = init_board()
        valid = get_valid_moves(board, 1)
        if len(valid) >= 2:
            fake_mo = [valid[0]]
            result = agent_fn(board, 1, fake_mo, 0)
            assert result in fake_mo


# ===========================================================================
# 2. NN Agent vs Random (Phase 1 — CẦN weights đã train)
# ===========================================================================

@SKIP_NO_WEIGHTS
class TestNNAgentVsRandom:
    """
    Chạy SAU KHI train xong. Yêu cầu: checkpoints/best.pt.
    Mục tiêu Phase 1: thắng 100% (10/10 ván theo đề bài).
    Test này kiểm tra 20 ván (10X + 10O) để cover cả 2 màu.
    """

    @pytest.fixture(scope='class')
    def net(self):
        n = NetWrapper(path=BEST_WEIGHTS, device='cpu')
        n.set_eval()
        return n

    def test_wins_as_X_10_games(self, net):
        """Agent (X) phải thắng 10/10 ván."""
        wins = 0
        for i in range(10):
            agent_fn = make_nn_agent_fn(net, sims=100)
            result = run_one_game(agent_fn, agent_as=1, sims=100)
            print(f"  Game {i+1} (X): {result}")
            if agent_wins(result, 1):
                wins += 1
        print(f"  Wins as X: {wins}/10")
        assert wins == 10, f"Agent (X) only won {wins}/10 games"

    def test_wins_as_O_10_games(self, net):
        """Agent (O) phải thắng 10/10 ván."""
        wins = 0
        for i in range(10):
            agent_fn = make_nn_agent_fn(net, sims=100)
            result = run_one_game(agent_fn, agent_as=-1, sims=100)
            print(f"  Game {i+1} (O): {result}")
            if agent_wins(result, -1):
                wins += 1
        print(f"  Wins as O: {wins}/10")
        assert wins == 10, f"Agent (O) only won {wins}/10 games"

    @pytest.mark.slow
    def test_tournament_20_games_100_percent(self, net):
        """Tournament 20 ván (10X + 10O) — phải thắng 100%."""
        stats = run_tournament(
            lambda: make_nn_agent_fn(net, sims=100),
            n_games=20,
            time_limit=3.2,
        )
        print(f"\n  NN vs Random: {stats['wins']}/20 wins "
              f"(TLE={stats['tles']}, INVALID={stats['invalids']})")
        for agent_as, result in stats['results']:
            symbol = 'X' if agent_as == 1 else 'O'
            status = 'WIN' if agent_wins(result, agent_as) else f'LOSE({result})'
            print(f"    [{symbol}] {status}")
        assert stats['tles'] == 0, f"TLE occurred {stats['tles']} times"
        assert stats['invalids'] == 0, f"Invalid moves: {stats['invalids']} times"
        assert stats['wins'] == 20, \
            f"Winrate {stats['wins']}/20 — must be 100% for Phase 1"

    def test_no_tle_per_move(self, net):
        """Mỗi nước đi phải < 3.2 giây (3 game mẫu)."""
        agent_fn = make_nn_agent_fn(net, sims=100)
        board = init_board()
        player = 1
        mo = []
        max_elapsed = 0.0

        for move_count in range(20):   # đo 20 nước đầu
            valid = get_valid_moves(board, player)
            if not valid:
                break
            t0 = time.time()
            mv = agent_fn(board, player, mo, move_count)
            elapsed = time.time() - t0
            max_elapsed = max(max_elapsed, elapsed)
            assert elapsed < 3.2, f"Move {move_count} took {elapsed:.2f}s > 3.2s"
            if mv is None or mv not in valid:
                break
            mo = act_moves(mv, player, board)
            player = -player

        print(f"\n  Max time per move: {max_elapsed:.3f}s")


# ===========================================================================
# 3. Minimax Agent vs Random
# ===========================================================================

@SKIP_NO_MINIMAX
class TestMinimaxAgentVsRandom:
    """
    Minimax là Plan B — không cần weights, chạy được ngay.
    Mục tiêu: thắng 100% vs random.
    """

    @pytest.fixture(scope='class')
    def agent(self):
        return MinimaxAgent(max_time=2.8)

    def test_wins_as_X_10_games(self, agent):
        wins = 0
        for i in range(10):
            agent_fn = make_minimax_agent_fn(agent)
            result = run_one_game(agent_fn, agent_as=1)
            print(f"  Game {i+1} (X): {result}")
            if agent_wins(result, 1):
                wins += 1
        print(f"  Minimax wins as X: {wins}/10")
        assert wins == 10, f"Minimax (X) only won {wins}/10"

    def test_wins_as_O_10_games(self, agent):
        wins = 0
        for i in range(10):
            agent_fn = make_minimax_agent_fn(agent)
            result = run_one_game(agent_fn, agent_as=-1)
            print(f"  Game {i+1} (O): {result}")
            if agent_wins(result, -1):
                wins += 1
        print(f"  Minimax wins as O: {wins}/10")
        assert wins == 10, f"Minimax (O) only won {wins}/10"

    @pytest.mark.slow
    def test_tournament_20_games_100_percent(self, agent):
        stats = run_tournament(
            lambda: make_minimax_agent_fn(agent),
            n_games=20,
        )
        print(f"\n  Minimax vs Random: {stats['wins']}/20 wins "
              f"(TLE={stats['tles']}, INVALID={stats['invalids']})")
        assert stats['wins'] == 20, \
            f"Minimax winrate {stats['wins']}/20 must be 100%"

    def test_no_tle_per_move(self, agent):
        """Mỗi nước đi phải < 3.2 giây."""
        agent_fn = make_minimax_agent_fn(agent)
        board = init_board()
        player = 1
        mo = []
        max_elapsed = 0.0

        for move_count in range(20):
            valid = get_valid_moves(board, player)
            if not valid:
                break
            t0 = time.time()
            mv = agent_fn(board, player, mo, move_count)
            elapsed = time.time() - t0
            max_elapsed = max(max_elapsed, elapsed)
            assert elapsed < 3.2, f"Move {move_count} took {elapsed:.2f}s > 3.2s"
            if mv is None or mv not in valid:
                break
            mo = act_moves(mv, player, board)
            player = -player

        print(f"\n  Minimax max time per move: {max_elapsed:.3f}s")


# ===========================================================================
# 4. NN vs Minimax Tournament (so sánh 2 plan — CẦN weights)
# ===========================================================================

@SKIP_NO_WEIGHTS
@SKIP_NO_MINIMAX
class TestNNVsMinimaxTournament:
    """
    Tournament giữa NN và Minimax — quyết định submission chính (D14 trong plan).
    Bên thắng > 55% ván → chọn bên đó nộp.
    """

    @pytest.fixture(scope='class')
    def net(self):
        n = NetWrapper(path=BEST_WEIGHTS, device='cpu')
        n.set_eval()
        return n

    @pytest.mark.slow
    def test_nn_vs_minimax_20_games(self, net):
        """
        20 ván NN vs Minimax (10 NN=X, 10 NN=O).
        Không có assert cứng — chỉ in kết quả để user quyết định.
        Assert mềm: NN phải >= 40% (không bị đại bại).
        """
        minimax_agent = MinimaxAgent(max_time=2.8)
        wins_nn = losses_nn = draws = 0

        for g in range(20):
            nn_as = 1 if g % 2 == 0 else -1
            minimax_as = -nn_as

            # Tạo MCTS mới mỗi ván
            mcts = MCTS(net, dirichlet_eps=0.0)

            def nn_fn(board, player, mo, move_count, _mcts=mcts):
                state = board_to_state(board, player, mo, move_count)
                pi = _mcts.search(state, num_simulations=100)
                action = int(np.argmax(pi))
                mv = decode_move(action)
                legal = engine_legal_moves(state)
                if not legal:
                    return None
                return mv if (mv and mv in legal) else legal[0]

            def minimax_fn(board, player, mo, move_count, _ag=minimax_agent):
                state = board_to_state(board, player, mo, move_count)
                return _ag.choose(state, remain_time=99.0)

            board = init_board()
            player = 1
            mo = []
            result = None

            for move_count in range(100):
                valid = get_valid_moves(board, player)
                if not valid:
                    result = 1.0 if player == -1 else -1.0
                    break
                if player == nn_as:
                    mv = nn_fn(board, player, mo, move_count)
                else:
                    mv = minimax_fn(board, player, mo, move_count)
                if mv is None:
                    result = 1.0 if player == -1 else -1.0
                    break
                mo = act_moves(mv, player, board)
                player = -player
            else:
                x_count = sum(board[i][j] == 1 for i in range(5) for j in range(5))
                result = 1.0 if x_count > 8 else (-1.0 if x_count < 8 else 0.0)

            nn_won = agent_wins(result, nn_as)
            if nn_won:
                wins_nn += 1
            elif result == 0.0:
                draws += 1
            else:
                losses_nn += 1

            symbol = 'X' if nn_as == 1 else 'O'
            print(f"  Game {g+1:2d} [NN={symbol}]: {result}  → "
                  f"{'NN wins' if nn_won else ('draw' if result == 0.0 else 'Minimax wins')}")

        winrate = wins_nn / 20
        print(f"\n  NN vs Minimax: {wins_nn}W / {draws}D / {losses_nn}L  (winrate={winrate:.0%})")
        if winrate >= 0.55:
            print("  → RECOMMENDATION: Nộp NN agent (NN > Minimax 55%+)")
        else:
            print("  → RECOMMENDATION: Nộp Minimax agent (NN chưa đủ mạnh)")

        assert winrate >= 0.40, \
            f"NN bị đại bại: chỉ thắng {wins_nn}/20. Cần train thêm."
