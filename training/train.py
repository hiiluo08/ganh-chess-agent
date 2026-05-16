import copy
import json
import torch
import torch.optim as optim
import torch.nn.functional as F
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.net import CoGanhConvolutionNet, NetWrapper
from training.self_play import run_self_play_batch
from training.replay_buffer import ReplayBuffer
from training.evaluate import evaluate_nets

CHECKPOINT_DIR  = os.path.join(os.path.dirname(__file__), '..', 'checkpoints')
BEST_WEIGHTS    = os.path.join(CHECKPOINT_DIR, 'best.pt')
BUFFER_SAVE     = os.path.join(CHECKPOINT_DIR, 'replay_buffer.npz')
TRAIN_STATE     = os.path.join(CHECKPOINT_DIR, 'train_state.json')


def train_epoch(net_wrapper, buffer, batch_size=256, lr=1e-3):
    """
    1 epoch training: sample 1 batch từ buffer, tính loss, cập nhật weights.

    Loss = policy_loss (cross-entropy) + value_loss (MSE) + L2 regularization

    Output: (policy_loss, value_loss) của batch này
    """
    net = net_wrapper.net
    net.train()
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)

    states, pis, zs = buffer.sample(batch_size)
    states = torch.FloatTensor(states).to(net_wrapper.device)   # (B, 6, 5, 5)
    pis    = torch.FloatTensor(pis).to(net_wrapper.device)      # (B, 200)
    zs     = torch.FloatTensor(zs).to(net_wrapper.device)       # (B,)

    log_p, v = net(states)      # log_p: (B, 200), v: (B,)

    p_loss = -(pis * log_p).sum(dim=1).mean()       # cross-entropy với MCTS target
    v_loss = F.mse_loss(v, zs)                      # MSE với outcome target

    loss = p_loss + v_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    net.eval()
    return float(p_loss), float(v_loss)


def run_training_iterations(
    num_iterations   = 50,
    n_games_per_iter = 200,
    sims_per_move    = 100,
    batch_size       = 256,
    epochs_per_iter  = 10,
    eval_games       = 40,
    eval_sims        = 50,
    promote_threshold = 0.55,
    buffer_max_size  = 50_000,
    lr               = 1e-3,
):
    """
    Vòng lặp training chính theo AlphaZero style. Hỗ trợ resume.

    Mỗi lần chạy sẽ tự động tiếp tục từ iteration đã lưu trong
    checkpoints/train_state.json. Truyền num_iterations để chạy thêm N
    iterations nữa kể từ điểm hiện tại.

    Mỗi iteration:
        1. Self-play: tạo n_games_per_iter ván → thêm vào buffer
        2. Training: epochs_per_iter lần train trên buffer
        3. Evaluate: new vs old trên eval_games ván
        4. Promote nếu winrate >= promote_threshold, revert nếu không
        5. Lưu checkpoint + buffer + train_state
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # --- Resume state ---
    start_iter = 1
    if os.path.exists(TRAIN_STATE):
        with open(TRAIN_STATE) as f:
            state = json.load(f)
        start_iter = state.get('next_iter', 1)
        print(f"Resuming from iteration {start_iter}  (total done so far: {start_iter - 1})")
    else:
        print("Starting fresh training.")

    end_iter = start_iter + num_iterations - 1

    net = NetWrapper(device=device)
    if os.path.exists(BEST_WEIGHTS):
        net.load(BEST_WEIGHTS)
        print(f"Loaded weights from {BEST_WEIGHTS}")

    buffer = ReplayBuffer(max_size=buffer_max_size)
    if os.path.exists(BUFFER_SAVE):
        buffer.load(BUFFER_SAVE)
        print(f"Loaded replay buffer: {len(buffer)} examples")

    for it in range(start_iter, end_iter + 1):
        print(f"\n{'='*50}")
        print(f"Iteration {it}  [this run: {it - start_iter + 1}/{num_iterations}]")
        print(f"{'='*50}")

        # ---- 1. Self-play ----
        print("[ Self-play ]")
        net.set_eval()
        examples = run_self_play_batch(net, n_games=n_games_per_iter,
                                       sims_per_move=sims_per_move)
        buffer.add(examples)
        print(f"Buffer size: {len(buffer)}/{buffer_max_size}")

        if len(buffer) < batch_size:
            print("Buffer too small, skipping training this iteration.")
            continue

        # ---- 2. Training ----
        print("[ Training ]")
        old_state_dict = copy.deepcopy(net.net.state_dict())

        total_p_loss = total_v_loss = 0.0
        for epoch in range(epochs_per_iter):
            p_loss, v_loss = train_epoch(net, buffer, batch_size=batch_size, lr=lr)
            total_p_loss += p_loss
            total_v_loss += v_loss

        avg_p = total_p_loss / epochs_per_iter
        avg_v = total_v_loss / epochs_per_iter
        print(f"  policy_loss={avg_p:.4f}  value_loss={avg_v:.4f}")

        # ---- 3. Evaluate ----
        print("[ Evaluate ]")
        old_net = NetWrapper(device=device)
        old_net.net.load_state_dict(old_state_dict)
        old_net.set_eval()

        winrate = evaluate_nets(net, old_net, n_games=eval_games, sims=eval_sims)
        print(f"  New vs Old winrate: {winrate:.2f}  (threshold={promote_threshold})")

        # ---- 4. Promote or revert ----
        if winrate >= promote_threshold:
            print("  Promoted! Saving checkpoint.")
            net.save(BEST_WEIGHTS)
            ckpt = os.path.join(CHECKPOINT_DIR, f'iter_{it:03d}.pt')
            net.save(ckpt)
        else:
            print("  Not better. Reverting weights.")
            net.net.load_state_dict(old_state_dict)
            net.set_eval()

        # ---- 5. Save resume state ----
        buffer.save(BUFFER_SAVE)
        with open(TRAIN_STATE, 'w') as f:
            json.dump({'next_iter': it + 1, 'completed': it}, f)
        print(f"  [Saved] buffer={len(buffer)} examples, next_iter={it + 1}")

    print(f"\nDone! Completed iterations {start_iter}–{end_iter}.")
    print(f"Best weights: {BEST_WEIGHTS}")
    print(f"To continue: python training/train.py --iterations N")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=10,
                        help='Số iterations chạy trong lần này (default: 10)')
    parser.add_argument('--games',      type=int, default=200,
                        help='Số ván self-play mỗi iteration (default: 200)')
    parser.add_argument('--sims',       type=int, default=100,
                        help='Số MCTS sims mỗi nước (default: 100)')
    args = parser.parse_args()

    run_training_iterations(
        num_iterations   = args.iterations,
        n_games_per_iter = args.games,
        sims_per_move    = args.sims,
    )
