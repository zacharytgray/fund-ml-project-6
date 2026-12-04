# reinforcement learning agents for project 6: tabular q-learning, dqn, reinforce, and
# epsilon-greedy and ucb on a multi-armed bandit.
#
# you read this file but do not edit it. the notebooks call train_q_learning, train_dqn,
# train_reinforce, and run_bandit with the settings you choose.
#
# dqn is adapted from the university of waterloo cs486/686 winter 2026 assignment 4 (reinforcement learning) dqn code.
#
# reinforce is adapted from the pytorch examples repository,
# reinforcement_learning/reinforce.py (https://github.com/pytorch/examples),
# which carries this notice:
#
#   BSD 3-Clause License
#
#   Copyright (c) 2017, Pytorch contributors
#   All rights reserved.
#
#   Redistribution and use in source and binary forms, with or without
#   modification, are permitted provided that the following conditions are met:
#
#   * Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#
#   * Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#
#   * Neither the name of the copyright holder nor the names of its
#     contributors may be used to endorse or promote products derived from
#     this software without specific prior written permission.
#
#   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#   AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#   IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#   DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#   FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#   DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#   SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#   CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
#   OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import collections
import io
import random
import time

import gymnasium as gym
import numpy as np
import torch
from PIL import Image


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def running_mean(values, window):
    # mean of the last `window` values at every position (fewer at the start)
    values = np.asarray(values, dtype=float)
    sums = np.cumsum(values)
    out = np.empty_like(values)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out[i] = (sums[i] - (sums[start - 1] if start > 0 else 0.0)) / (i - start + 1)
    return out


# ---------------------------------------------------------------------------
# tabular q-learning
# ---------------------------------------------------------------------------

def greedy_action(Q, s, rng):
    # argmax over actions, ties broken at random
    values = Q[s].tolist()
    best = max(values)
    ties = [a for a, v in enumerate(values) if v == best]
    return ties[0] if len(ties) == 1 else ties[rng.integers(len(ties))]


def epsilon_greedy_action(Q, s, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return greedy_action(Q, s, rng)


def train_q_learning(env, episodes, epsilon, gamma, seed):
    # tabular q-learning with alpha = 1 / n(s, a) and a constant epsilon
    rng = np.random.default_rng(seed)
    n_states, n_actions = env.observation_space.n, env.action_space.n
    Q = np.zeros((n_states, n_actions))
    n = np.zeros((n_states, n_actions))
    rewards = np.zeros(episodes)

    s, _ = env.reset(seed=seed)
    for episode in range(episodes):
        if episode > 0:
            s, _ = env.reset()
        done = False
        while not done:
            a = epsilon_greedy_action(Q, s, epsilon, rng)
            s_next, r, terminated, truncated, _ = env.step(a)

            # learning rate 1 / n(s, a)
            n[s, a] += 1
            alpha = 1.0 / n[s, a]

            # a terminal state has no future value; a time limit does not end the task
            target = r if terminated else r + gamma * max(Q[s_next].tolist())
            Q[s, a] += alpha * (target - Q[s, a])

            rewards[episode] += r
            s = s_next
            done = terminated or truncated
    return Q, rewards


def greedy_policy(Q):
    # one action per state; ties go to the lowest action number
    return Q.argmax(axis=1)


def evaluate_policy(env, policy, episodes, seed):
    # fraction of episodes that end with a reward, following the policy exactly
    successes = 0
    s, _ = env.reset(seed=seed)
    for episode in range(episodes):
        if episode > 0:
            s, _ = env.reset()
        done = False
        while not done:
            s, r, terminated, truncated, _ = env.step(int(policy[s]))
            done = terminated or truncated
        successes += r > 0
    return successes / episodes


# ---------------------------------------------------------------------------
# helpers shared by dqn and reinforce
# ---------------------------------------------------------------------------

def to_tensor(x):
    return torch.tensor(np.asarray(x, dtype=np.float32))


def make_env(name, seed, render_mode=None):
    env = gym.make(name, render_mode=render_mode)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


# ---------------------------------------------------------------------------
# dqn
# ---------------------------------------------------------------------------

class ReplayBuffer:

    # holds the last `size` transitions (s, a, r, s', done)
    def __init__(self, size):
        self.buf = collections.deque(maxlen=size)

    def add(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))

    # a minibatch of n transitions, drawn uniformly at random
    def sample(self, n):
        minibatch = random.sample(self.buf, n)
        S, A, R, S2, D = zip(*minibatch)
        return (to_tensor(S), torch.tensor(A, dtype=torch.long), to_tensor(R),
                to_tensor(S2), to_tensor(D))


def q_network(obs_n, act_n, hidden):
    return torch.nn.Sequential(
        torch.nn.Linear(obs_n, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, act_n),
    )


# copy the weights of `source` into `target`
def update(target, source):
    for tp, p in zip(target.parameters(), source.parameters()):
        tp.data.copy_(p.data)


def train_dqn(env_name, seed, episodes, gamma=0.99, minibatch_size=10, target_update=10,
              learning_rate=5e-4, hidden=512, buffer_size=10000, train_after_episodes=10,
              train_steps=5, start_epsilon=1.0, epsilon_steps=10000, end_epsilon=0.01):
    set_seed(seed)
    env = make_env(env_name, seed)
    obs_n, act_n = env.observation_space.shape[0], env.action_space.n

    buf = ReplayBuffer(buffer_size)
    Q = q_network(obs_n, act_n, hidden)
    Qt = q_network(obs_n, act_n, hidden)
    update(Qt, Q)
    opt = torch.optim.Adam(Q.parameters(), lr=learning_rate)
    epsilon = start_epsilon

    returns, lengths = [], []
    start = time.perf_counter()
    for epi in range(episodes):

        # play one episode with the epsilon-greedy policy and store every transition
        s, _ = env.reset()
        done, total, steps = False, 0.0, 0
        while not done:
            if random.random() < epsilon:
                a = random.randrange(act_n)
            else:
                with torch.no_grad():
                    a = int(torch.argmax(Q(to_tensor(s))))
            # epsilon falls a little after every step, down to end_epsilon
            epsilon = max(end_epsilon, epsilon - 1.0 / epsilon_steps)

            s2, r, terminated, truncated, _ = env.step(a)
            # only a real terminal state cuts off the future value, not a time limit
            buf.add(s, a, r, s2, float(terminated))
            s, total, steps = s2, total + r, steps + 1
            done = terminated or truncated
        returns.append(total)
        lengths.append(steps)

        # train after collecting enough experience
        if epi >= train_after_episodes:
            for _ in range(train_steps):
                S, A, R, S2, D = buf.sample(minibatch_size)
                qvalues = Q(S).gather(1, A.view(-1, 1)).squeeze(1)
                with torch.no_grad():
                    q2values = Qt(S2).max(dim=1).values
                targets = R + gamma * q2values * (1 - D)
                loss = torch.nn.functional.mse_loss(qvalues, targets)
                opt.zero_grad()
                loss.backward()
                opt.step()

            # copy Q into the target network every target_update training episodes
            if (epi - train_after_episodes + 1) % target_update == 0:
                update(Qt, Q)

    seconds = time.perf_counter() - start
    env.close()

    def act(obs):
        with torch.no_grad():
            return int(torch.argmax(Q(to_tensor(obs))))

    return {"returns": np.array(returns), "steps": np.array(lengths), "seconds": seconds, "act": act}


# ---------------------------------------------------------------------------
# reinforce
# ---------------------------------------------------------------------------

class Policy(torch.nn.Module):

    def __init__(self, obs_n, act_n, hidden):
        super().__init__()
        self.affine1 = torch.nn.Linear(obs_n, hidden)
        self.affine2 = torch.nn.Linear(hidden, act_n)

    # action probabilities pi(a | s)
    def forward(self, x):
        x = torch.relu(self.affine1(x))
        return torch.softmax(self.affine2(x), dim=-1)


def train_reinforce(env_name, seed, episodes, gamma=0.99, learning_rate=1e-2, hidden=128):
    set_seed(seed)
    env = make_env(env_name, seed)
    obs_n, act_n = env.observation_space.shape[0], env.action_space.n

    policy = Policy(obs_n, act_n, hidden)
    opt = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    eps = np.finfo(np.float32).eps.item()

    returns, lengths = [], []
    start = time.perf_counter()
    for epi in range(episodes):

        # generate one episode with the current policy
        s, _ = env.reset()
        states, actions, rewards = [], [], []
        done = False
        while not done:
            with torch.no_grad():
                a = int(torch.multinomial(policy(to_tensor(s)), 1))
            states.append(s)
            actions.append(a)
            s, r, terminated, truncated, _ = env.step(a)
            rewards.append(r)
            done = terminated or truncated
        returns.append(sum(rewards))
        lengths.append(len(rewards))

        # G_n, the discounted return from every step n to the end of the episode
        G, R = [], 0.0
        for r in reversed(rewards):
            R = r + gamma * R
            G.append(R)
        G = torch.tensor(G[::-1])
        # scale the returns to mean 0 and standard deviation 1 within the episode
        G = (G - G.mean()) / (G.std() + eps) if len(G) > 1 else G * 0

        # log pi(a_n | s_n) for every step of the episode, in one pass
        probs = policy(to_tensor(states))
        log_probs = torch.log(probs.gather(1, torch.tensor(actions).view(-1, 1)).squeeze(1))

        # one gradient step on the sum over steps of gamma^n G_n log pi(a_n | s_n)
        discounts = gamma ** torch.arange(len(G), dtype=torch.float32)
        loss = -(discounts * G * log_probs).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()

    seconds = time.perf_counter() - start
    env.close()

    def act(obs):
        with torch.no_grad():
            return int(torch.argmax(policy(to_tensor(obs))))

    return {"returns": np.array(returns), "steps": np.array(lengths), "seconds": seconds, "act": act}


# ---------------------------------------------------------------------------
# a short animation of a trained agent
# ---------------------------------------------------------------------------

def record_gif(env_name, act, seed, max_steps=1000, every=2, scale=0.5, fps=25):
    # plays one episode with act(obs) and returns it as gif bytes, with its return
    env = make_env(env_name, seed, render_mode="rgb_array")
    s, _ = env.reset(seed=seed)
    frames, total, done, t = [], 0.0, False, 0
    while not done and t < max_steps:
        if t % every == 0:
            frame = Image.fromarray(env.render())
            frames.append(frame.resize((int(frame.width * scale), int(frame.height * scale))))
        s, r, terminated, truncated, _ = env.step(act(s))
        total += r
        done = terminated or truncated
        t += 1
    env.close()

    palette = [f.convert("P", palette=Image.ADAPTIVE, colors=32) for f in frames]
    out = io.BytesIO()
    palette[0].save(out, format="GIF", save_all=True, append_images=palette[1:],
                    duration=int(1000 * every / fps), loop=0, optimize=True)
    return out.getvalue(), total


# ---------------------------------------------------------------------------
# multi-armed bandit: epsilon-greedy and ucb
# ---------------------------------------------------------------------------

class GaussianBandit:
    # arm a pays a reward drawn from a normal distribution with mean means[a] and
    # standard deviation stds[a]. every pull draws noise for all arms and pays the
    # chosen one, so two agents with the same seed face the same draws

    def __init__(self, means, stds, seed):
        self.means = np.asarray(means, dtype=float)
        self.stds = np.asarray(stds, dtype=float)
        self.best_mean = float(self.means.max())
        self.rng = np.random.default_rng(seed)
        self.noise = np.zeros((0, len(self.means)))
        self.next = 0

    def pull(self, arm):
        # standard normal noise, drawn 1,000 pulls at a time
        if self.next == len(self.noise):
            self.noise = self.rng.standard_normal((1000, len(self.means)))
            self.next = 0
        z = self.noise[self.next, arm]
        self.next += 1
        return self.means[arm] + self.stds[arm] * z


def choose_epsilon_greedy(estimates, epsilon, rng):
    # a random arm with probability epsilon, otherwise the arm with the largest estimate
    if rng.random() < epsilon:
        return int(rng.integers(len(estimates)))
    return int(np.argmax(estimates))


def choose_ucb(estimates, counts, t, c):
    # the arm with the largest estimate plus exploration bonus c * sqrt(ln t / n(a)),
    # where t is the number of pulls so far
    return int(np.argmax(estimates + c * np.sqrt(np.log(t) / counts)))


def run_bandit(agent, means, stds, steps, seed, epsilon=0.1, c=2.0):
    # one run of "epsilon-greedy" or "ucb" on a gaussian bandit. the estimate of each
    # arm is the mean of the rewards it has paid so far
    bandit = GaussianBandit(means, stds, seed)
    rng = np.random.default_rng([seed, 1])
    k = len(bandit.means)
    estimates = np.zeros(k)
    counts = np.zeros(k)
    rewards = np.zeros(steps)
    arms = np.zeros(steps, dtype=int)
    history = np.zeros((steps, k))
    for t in range(steps):
        if t < k:
            # pull every arm once, so every estimate starts from one reward
            arm = t
        elif agent == "epsilon-greedy":
            arm = choose_epsilon_greedy(estimates, epsilon, rng)
        elif agent == "ucb":
            arm = choose_ucb(estimates, counts, t, c)
        else:
            raise ValueError(f"unknown agent {agent!r}")
        reward = bandit.pull(arm)

        # running mean of the rewards of this arm
        counts[arm] += 1
        estimates[arm] += (reward - estimates[arm]) / counts[arm]

        rewards[t] = reward
        arms[t] = arm
        history[t] = estimates
    return {"rewards": rewards, "arms": arms, "estimates": history, "best_mean": bandit.best_mean}
