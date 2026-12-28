# Phase 7: Residual policy/value network

**Files:** `models/alphazero_network.py`, `models/residual_block.py`, `models/blocks.py`, `models/registry.py`, `agents/policy_agent.py`, `training/training_config.py`, `training/session.py`, `training/ppo_trainer.py`, `scripts/benchmark_network.py`
**Tests:** `tests/unit/test_alphazero_network.py`, `tests/unit/test_residual_block.py`

## Problem

Phase 6 ended with the network as the next bottleneck. The policy learned to win material but never to convert a won position, and the critic could not tell a won position from a drawn one (+0.28 and +0.29). The `ActorCriticNetwork` of Phase 5 is a plain stack of four 3×3 convolutions with no normalisation:

```python
# models/blocks.py
def conv_layers(channels: int, num_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(NUM_PLANES, channels, kernel_size=3, padding=1),
        nn.ReLU(),
    ]
    for _ in range(num_layers - 1):
        layers += [
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        ]
    # ...
```

Two things limit it:

- **It cannot see the whole board.** Each 3×3 convolution lets a square see one square further in every direction. After 4 layers, a square sees at most 4 squares away. The policy logit for a move from a1 is computed at a1, so it cannot depend on a piece on h8, 7 squares away. A rook move that delivers mate along an open file can be invisible to the square it starts from.
- **It cannot get much deeper.** Stacking more plain convolutions makes the gradient pass through more and more layers before it reaches the first ones, and plain stacks of 10 or more layers become hard to train.

Phase 8 (MCTS) will also call the network hundreds of times per move, so its speed matters for the first time.

This phase builds the network used by AlphaZero: a **residual tower** with **batch normalisation**, followed by a policy head and a value head. It plugs into everything that already exists (the `PolicyAgent`, the PPO and self-play trainers, checkpoints), so it can be tested with the Phase 5 and 6 training loops before MCTS exists.

## Theory

### The shape of an AlphaZero network

```
encoded board (B, 20, 8, 8)
      │
   stem: 3×3 conv → batch norm → ReLU                       (B, C, 8, 8)
      │
   residual tower: N blocks                                  (B, C, 8, 8)
      │
      ├── policy head: 3×3 conv → BN → ReLU → 1×1 conv (73)  → flatten → (B, 4672) logits
      │
      └── value head:  1×1 conv (4) → BN → ReLU → flatten → linear 64 → ReLU → linear 1 → tanh → (B,)
```

Every layer before the heads keeps the 8×8 shape: the board is never downsampled. Chess has no "zoomed out" view that loses nothing; a pawn one square further changes everything. The network gets its range from depth instead.

The original AlphaZero used 19 blocks of 256 channels. The roadmap starts much smaller (4 to 6 blocks, 64 to 128 channels), because the training budget here is minutes to hours on one GPU, not days on thousands of TPUs.

### Residual blocks

A residual block computes `y = ReLU(x + F(x))`, where `F` is two 3×3 convolutions with batch norm:

```python
# models/residual_block.py
    def forward(self, x):
        skip = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)

        x = x + skip

        return self.relu(x)
```

The block learns a **correction** `F(x)` to its input, not a new representation from scratch. Two consequences:

- **A block can do nothing.** If `F(x) = 0`, the block passes its input through (up to the final ReLU). Adding blocks can therefore never make the network worse in principle: an extra block can learn to be the identity. A plain stack has to learn the identity with its weights, which is hard.
- **The gradient has a short path.** The derivative of `x + F(x)` with respect to `x` is `1 + F'(x)`. The `1` carries the gradient back through the skip connection unchanged, however small `F'` is. Through a tower of N blocks, there is always a path that skips every `F`.

Both are tested directly. Setting the scale of the second batch norm to 0 makes `F(x) = 0` exactly, and the block then reduces to `ReLU(x)`, with the whole gradient flowing through the skip path:

```python
# tests/unit/test_residual_block.py
def test_zero_residual_branch_is_the_identity_plus_relu():
    block = zero_residual(ResidualBlock(16)).eval()
    x = torch.randn(3, 16, 8, 8)
    assert torch.allclose(block(x), torch.relu(x))


def test_gradient_reaches_the_input_through_the_skip_connection():
    block = zero_residual(ResidualBlock(16))
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    block(x).sum().backward()

    # F(x) contributes nothing, so the whole gradient comes from the skip path: d relu(x) / dx
    assert torch.equal(x.grad, (x > 0).float())
```

At the scale of the network, `test_gradient_reaches_the_stem_through_a_deep_tower` checks that an 8-block tower still delivers a non-zero gradient to the first convolution.

### Receptive field

With the stem, 2 convolutions per block and the 3×3 convolution of the policy head, a tower of N blocks has `2N + 2` layers of 3×3 convolutions. Each one extends the range by one square:

| Network | 3×3 layers before the policy logits | Range (squares) | Sees the whole board from any square? |
| --- | --- | --- | --- |
| `ActorCriticNetwork`, 4 layers | 4 | 4 | No |
| `AlphaZeroNetwork`, 4 blocks | 10 | 10 | Yes (7 needed, a1 to h8) |
| `AlphaZeroNetwork`, 6 blocks | 14 | 14 | Yes, twice over |

The value head does not have this problem in either network: it flattens the board into a linear layer, which sees every square. The range matters for the policy, which is computed square by square.

### Batch normalisation

Batch norm normalises each channel to mean 0 and variance 1, then rescales it with two learned parameters (scale γ, shift β). It keeps the activations in a stable range as the tower gets deeper, which allows larger learning rates and makes deep towers trainable at all.

Two details follow from how it works:

- **Convolutions before a batch norm have no bias.** Batch norm subtracts the mean of each channel, which removes any constant bias the convolution added; its own β plays that role. `conv_bn_relu` and `ResidualBlock` use `bias=False`. The last 1×1 convolution of the policy head is **not** followed by a batch norm, so it keeps its bias: without it, every move type would be stuck with the same baseline logit.
- **It behaves differently in training and in play.** In `train()` mode it normalises with the statistics of the current batch and updates a running average of them. In `eval()` mode it uses that stored average. The difference is the main practical pitfall of this phase (see "Train and eval modes" below).

### Why the policy head is convolutional

The action encoding of Phase 3 stores a move at `move_type * 64 + from_square`:

```python
# environment/encoding.py
    index = move_type * 64 + from_square
    move_to_index[key] = index
```

The board planes store square `s` at row `rank(s)`, column `file(s)`, so a `(B, 73, 8, 8)` tensor flattened in PyTorch's order is exactly `move_type * 64 + rank * 8 + file = move_type * 64 + square`. The last 1×1 convolution of the policy head therefore computes the logit for "move type m from square s" **at square s**, from what the tower knows about that square. No reshaping or permutation is needed between the network and the encoding, and the same weights score a knight move from b1 and from g8: the head is translation-equivariant, like the board.

The `ActorCriticNetwork` used the same idea with a single 1×1 convolution. The AlphaZero head adds a 3×3 convolution with batch norm before it, so the logits can depend on the neighbourhood of the square, not only on the square itself.

### The value head

The value head reduces the board to 4 channels with a 1×1 convolution, flattens the 4×64 values, and passes them through a hidden layer of 64 units and a `tanh`. The value is in [−1, 1], from the point of view of the side to move, as in Phases 5 and 6 (+1: the side to move wins).

The 1×1 reduction keeps the head small: a linear layer on all 64 channels × 64 squares would need 4,096 inputs. AlphaZero uses 1 channel and 256 hidden units; 4 and 64 are the values `ActorCriticNetwork` already used, kept so the two networks differ only in the body and the batch norm.

## Implementation

### The network

```python
# models/alphazero_network.py
class AlphaZeroNetwork(nn.Module):
    """Maps the encoded boards (batch, 20, 8, 8) to move the logits (batch, 4672) and a value (batch,)."""

    def __init__(self, channels: int = 64, num_layers: int = 6, value_channels: int = 4, value_hidden: int = 64) -> None:
        super().__init__()
        if num_layers < 1:
            raise AlphaZeroNetworkError(f"Expected at least one ResBlock layer, got {num_layers}")

        self.stem = conv_bn_relu(NUM_PLANES, channels, 3)

        res_blocks: list[ResidualBlock] = []
        for _ in range(num_layers):
            res_blocks += [ResidualBlock(channels)]

        self.tower = nn.Sequential(*res_blocks)
        self.policy_head = nn.Sequential(
            conv_bn_relu(channels, channels, 3),
            nn.Conv2d(channels, NUM_MOVE_TYPES, kernel_size=1),
            nn.Flatten(),
        )
        # ... value head ...

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # ...
        shared = self.stem(planes)
        shared = self.tower(shared)
        move = self.policy_head(shared)
        value = self.value_head(shared).squeeze(-1)  # turn the dimensions from (B, 1) to (B,)
        return move, value
```

`AlphaZeroNetwork` has the same interface as `ActorCriticNetwork`: the same constructor arguments, `forward` returns `(logits, value)`, and `policy_logits` returns only the logits. Everything that takes a network (the `PolicyAgent`, `ppo_loss`, `snapshot`, `evaluate`) works with it unchanged. The `PolicyModel` type alias simply gained a third member:

```python
# agents/policy_agent.py
type PolicyModel = PolicyNetwork | ActorCriticNetwork | AlphaZeroNetwork
```

`num_layers` means residual blocks here, so each one is **two** convolutions. `AlphaZeroNetwork(num_layers=4)` is 10 convolution layers deep, against 4 for `ActorCriticNetwork(num_layers=4)`, and has 2.5 times the parameters (366,098 against 143,886).

### Choosing the network from the command line

The network class is stored by name in the registry, which already served checkpoints:

```python
# models/registry.py
MODEL_CLASSES: dict[str, type[PolicyNetwork] | type[ActorCriticNetwork]] = {"policy": PolicyNetwork, "actor_critic": ActorCriticNetwork, "alpha_zero": AlphaZeroNetwork}
```

`PPOConfig` gained a `model` field (default `"actor_critic"`, so existing commands are unchanged), validated against the registry so a typo fails at start-up:

```python
# training/training_config.py, in PPOConfig
    model: str = "actor_critic"

    @field_validator("model")
    @classmethod
    def known_model(cls, value: str) -> str:
        if value not in MODEL_CLASSES:
            raise ValueError(f"{value} model not found, expected model from {sorted(MODEL_CLASSES)}")

        return value
```

`train` now builds `create_session(config, config.model)` instead of the hard-coded `MODEL_NAME = "actor_critic"`. Because `SelfPlayConfig` extends `PPOConfig`, both trainers accept `--model alpha_zero`:

```bash
make train-ppo ARGS="--model alpha_zero --num-layers 6 --channels 64 --games-per-iteration 64 --learning-rate 1e-3 --iterations 200"
```

`save_checkpoint` writes the model name next to the weights, and `load_policy_network` rebuilds the right class from it, so `policy:path/to/checkpoint.pt` in `play_baseline.py` and `--reference-checkpoint` / `--pool-dirs` in self-play work with the new network too. `test_checkpoint_round_trip_through_the_registry` saves an `alpha_zero` checkpoint, reloads it through the registry, and checks that the reloaded network is in `eval()` mode and gives the same logits. Warm starting from a checkpoint of the other kind fails with a `ValueError` (Phase 6): an `actor_critic` checkpoint cannot initialise an `alpha_zero` network.

### Train and eval modes

With batch norm, the mode of the network changes its output. The tests pin down the three behaviours that matter:

```python
# tests/unit/test_alphazero_network.py
def test_eval_mode_is_deterministic_and_independent_of_the_batch():
    network = small_network().eval()
    with torch.no_grad():
        alone, _ = network(batch_of(POSITIONS[0]))
        in_batch, _ = network(batch_of(*POSITIONS))
        again, _ = network(batch_of(POSITIONS[0]))
    assert torch.equal(alone, again)
    assert torch.allclose(alone[0], in_batch[0], atol=1e-5)


def test_train_mode_depends_on_the_rest_of_the_batch():
    network = small_network().train()
    with torch.no_grad():
        alone, _ = network(batch_of(POSITIONS[0]))
        in_batch, _ = network(batch_of(*POSITIONS))
    assert not torch.allclose(alone[0], in_batch[0], atol=1e-5)


def test_only_train_mode_updates_running_statistics():
    # ...
    with torch.no_grad():
        network.eval()(planes)
    assert torch.equal(batch_norm.running_mean, before)

    with torch.no_grad():
        network.train()(planes)
    assert not torch.equal(batch_norm.running_mean, before)
```

In `train()` mode, the move chosen for a position depends on which other positions are in the batch, and `torch.no_grad()` does **not** prevent the running statistics from changing. During play, the `PolicyAgent` evaluates one position at a time, so in `train()` mode each position would be normalised by its own statistics, and every played position would also shift the stored averages.

None of this mattered for the networks of Phases 4 to 6, which have no batch norm, and the trainers never switched modes. They do now:

```python
# training/ppo_trainer.py
def run_iteration(iteration: int, session: TrainingSession, config: PPOConfig, pool: OpponentPool | None = None) -> PPOIterationStats:
    start = time.perf_counter()
    session.network.eval()
    rollout = collect_games(session.network, iteration=iteration, config=config, device=session.device, pool=pool)
    play_seconds = time.perf_counter() - start

    old_log_probs, advantages, returns = snapshot(session, rollout, config)
    session.network.train()
    diagnostics, epochs_run = learn(session, rollout, old_log_probs, advantages, returns, config)
```

`evaluate` in `session.py` also calls `session.network.eval()` before building the greedy agent. `load_policy_network` already returned networks in `eval()` mode, so past checkpoints in the opponent pool and the reference checkpoint play with their stored statistics.

### Batch norm and the PPO ratio

The order above has a side effect on PPO. `snapshot` computes `π_old` in `eval()` mode (stored statistics, as in play), while `learn` computes `π_θ` in `train()` mode (each minibatch's statistics). Before the first optimizer step, the two networks have the same weights, but not the same normalisation, so the ratio `π_θ / π_old` already starts slightly away from 1. `approx_kl` and `clip_fraction` then measure part batch-norm noise, part real policy change, and the early stop on `target_kl` can fire sooner than it should.

This is accepted for now, and listed as an optional item in the roadmap. Phase 9 removes it: the AlphaZero loss is supervised (cross-entropy to the MCTS visit counts and MSE to the result), with no ratio to an older policy, so `train()` to learn and `eval()` to play is exactly right there.

### Benchmark

`scripts/benchmark_network.py` measures forward passes per second, in `eval()` mode under `torch.no_grad()`, on random input, after 20 warm-up passes, synchronising the GPU before reading the clock:

```python
# scripts/benchmark_network.py
def positions_per_second(network: nn.Module, batch_size: int, device: torch.device, repeats: int = 200) -> float:
    network.eval()
    planes = torch.randn(batch_size, NUM_PLANES, 8, 8, device=device)
    with torch.no_grad():
        for _ in range(20):  # warm-up
            network(planes)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            network(planes)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return batch_size * repeats / (time.perf_counter() - start)
```

Without the synchronisation, CUDA calls return as soon as the work is queued, and the timer would measure how fast Python can queue kernels, not how fast the GPU runs them.

## Results

### Tests

17 tests across `test_alphazero_network.py` and `test_residual_block.py`, all passing: output shapes for batches of 1 and 4, the value in the tanh range (on inputs scaled by 100), illegal moves at probability exactly 0 after masking, rejection of unbatched input and of a tower with 0 blocks, the residual block's identity and gradient path, the three batch norm behaviours, a legal move from a `PolicyAgent`, and the checkpoint round trip.

### Inference speed

RTX 4070 Ti SUPER, `python scripts/benchmark_network.py`. The `alpha_zero` PPO run below was training on the same GPU at the time (25% utilisation), so the numbers are a lower bound, but the ratios between networks hold.

| Network | Parameters | Positions/s, batch 1 | Positions/s, batch 256 | Batch 256 / batch 1 |
| --- | --- | --- | --- | --- |
| `actor_critic` 4×64 | 143,886 | 5,573 | 674,234 | 121× |
| `alpha_zero` 4×64 | 366,098 | 2,038 | 295,187 | 145× |
| `alpha_zero` 6×64 | 514,066 | 1,745 | 211,320 | 121× |
| `alpha_zero` 6×128 | 1,970,002 | 1,604 | 95,544 | 60× |
| `alpha_zero` 10×128 | 3,151,698 | 1,059 | 61,460 | 58× |

- **At batch 1, the size of the network barely matters.** Going from 0.5 M to 2 M parameters (6×64 to 6×128) costs 8% at batch 1, and 55% at batch 256. A single position does not fill the GPU: the time goes into launching kernels, and is roughly proportional to the **number of layers**, not their width. That is also why `actor_critic` (4 layers, no batch norm) is 2.7 times faster than `alpha_zero` 4×64 (10 convolutions, 10 batch norms) at batch 1, and only 2.3 times at batch 256.
- **Batching is worth two orders of magnitude.** 60 to 145 times more positions per second at batch 256 than at batch 1. Every game played so far evaluates one position at a time.
- **6×64 is the default.** It is the largest network that stays within 15% of the 4-block tower at batch 1, it sees the whole board twice over, and it fits the roadmap's starting range.

### What this means for MCTS

AlphaZero searches 800 simulations per move, each one a network evaluation. At batch 1 with 6×64:

```
800 evaluations / 1,745 per second ≈ 0.46 s per move
150 plies per game                  ≈ 69 s per game     (network time only)
32 games per iteration              ≈ 37 min per iteration
```

The PPO trainer plays the same 32 games in about 10 seconds. MCTS at batch 1 is therefore too slow to train with directly. Phase 8 will start with far fewer simulations (tens to a few hundred), and Phase 10's batched inference across games is where the 100× in the table above becomes available.

### Where the time goes in training

The network is not yet the bottleneck of the PPO loop. In the first 25 iterations of each run (64 games against `RandomAgent`, one forward pass per learner move):

| Run | Learner positions per iteration | Network time at benchmark speed | Measured play time | Learn time |
| --- | --- | --- | --- | --- |
| `actor_critic` 4×64 (Phase 5) | 9,681 | 1.7 s | 10.7 s | 0.34 s |
| `alpha_zero` 6×64 | 9,924 | 5.7 s | 15.7 s | 0.66 s |

The difference in play time (5 s) matches the difference in network time (4 s), and in both runs about 10 seconds per iteration go to everything else: python-chess, `encode_board`, `legal_mask`, and the random opponent. Phase 10 should profile this before optimising the network.

### First PPO run with the new network (in progress)

Run `runs/ppo/20261107-133908`: `alpha_zero` 6×64, PPO against `RandomAgent` from random weights, with the same settings as the Phase 5 run `runs/ppo/20261103-205551` (64 games per iteration, `learning_rate = 1e-3`, 400-ply limit). The run is set to 200 iterations; at the time of writing it had completed 41. Averages per range of iterations, with the Phase 5 run at the same point:

| Iterations | Network | Wins | Draws | Losses | Game length | Entropy | `approx_kl` | `clip_fraction` | Epochs run | Explained variance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0–24 | `actor_critic` | 6.7 | 40.8 | 4.6 | 302 | 2.82 | 0.015 | 0.20 | 3.8 | 0.08 |
| 0–24 | `alpha_zero` | 6.2 | 38.6 | 4.3 | 310 | 2.81 | 0.023 | 0.26 | 3.1 | 0.13 |
| 25–49 | `actor_critic` | 11.8 | 39.9 | 3.6 | 278 | 2.66 | 0.025 | 0.28 | 2.9 | 0.12 |
| 25–40 | `alpha_zero` | 10.1 | 37.6 | 4.2 | 292 | 2.66 | 0.024 | 0.29 | 3.2 | 0.18 |

Evaluation against `RandomAgent` (greedy, 40 games): 46.3% then 48.8% after 1,664 training games, against 43.8% and 56.3% for the Phase 5 run.

So far the two networks learn at about the same pace. The Phase 5 network only pulled away from random after about 10,000 games, so this run says nothing yet about whether the residual tower learns better; the comparison has to wait for the end of the run. Two observations already:

- **`approx_kl` starts higher.** 0.023 against 0.015 in the first 25 iterations, with a higher `clip_fraction` (0.26 against 0.20) and fewer epochs run (3.1 against 3.8). This fits the batch norm offset described above, but it is not a measurement of it: the networks also differ in depth and size. The roadmap's test (one minibatch in `train()` mode, no optimizer step) would separate the two.
- **The explained variance is slightly higher** (0.13 to 0.18 against 0.08 to 0.12), the first hint that the deeper value head (or the value of seeing the whole board) helps the critic.

## Lessons

- **Depth is a range, not only a capacity.** For a fully convolutional policy, the number of 3×3 layers decides how far each square can see. Four layers could not connect a1 and h8; the residual tower can, with room to spare.
- **Residual connections make depth free to try.** A block can learn to do nothing, and the gradient always has a path around it. The identity and gradient tests make that property checkable rather than assumed.
- **Batch norm turns `train()` and `eval()` into a correctness issue.** Without it the mode was irrelevant and never set. With it, play must happen in `eval()` mode, learning in `train()` mode, and the switch has to be explicit in every loop that does both. `torch.no_grad()` does not protect the running statistics.
- **At batch 1, the GPU is mostly idle.** Speed at batch 1 depends on the number of layers, not their width, and batching gives two orders of magnitude. This decides Phase 10's first optimisation (batched inference across games) before anything else is profiled.
- **Benchmark the network inside the loop, not only alone.** In the PPO loop, about 10 seconds per iteration are spent outside the network, for both networks. A faster network alone would not make training much faster.
- **Keep one interface for all networks.** Because `AlphaZeroNetwork` has the same constructor and outputs as `ActorCriticNetwork`, the new network went into the agent, both trainers, checkpoints, the opponent pool and the match script through one registry entry and one config field.

## Still open from the roadmap

- **Finish and compare the PPO run.** `runs/ppo/20261107-133908` should be compared to the Phase 5 run over the same number of games: win rate against random, evaluation against `MaterialAgent`, explained variance. The interesting question is whether the deeper critic separates won from drawn positions better than Phase 5's.
- **Self-play with the new network.** The drift toward draws (Phase 6) may partly come from the critic's limited view. A self-play run with `--model alpha_zero` (from random weights, or warm-started from the run above) would show whether the network helps, before MCTS.
- **Measure the batch norm offset in PPO** (optional): one minibatch through `ppo_loss` in `train()` mode with no optimizer step. If `approx_kl` is not close to 0, compute the snapshot in `train()` mode on the same minibatches. It disappears in Phase 9.
- **Small clean-ups.**
  - The `MODEL_CLASSES` type hint does not include `AlphaZeroNetwork`; `type[PolicyModel]` would cover all three classes.
  - `benchmark_network.py` imports `MODEL_CLASSES` without using it, and Ruff would reorder its imports.
  - The value head of `AlphaZeroNetwork` has trailing whitespace after each layer, which `make format` will remove.
