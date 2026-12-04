import jax
import jax.numpy as jnp
from flax import nnx
import optax
import gymnasium as gym
import numpy as np

class Policy(nnx.Module):
    """
    Neural network to act as policy for the agent.
    """
    def __init__(
        self,
        rngs: nnx.Rngs,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128
    ):
        self.fc1 = nnx.Linear(state_dim, hidden_dim, rngs=rngs)
        self.fc2 = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)
        self.fc3 = nnx.Linear(hidden_dim, action_dim, rngs=rngs)
   
    def __call__(self, state: jax.Array) -> jax.Array:
        x = nnx.relu(self.fc1(state))
        x = nnx.relu(self.fc2(x))
        return self.fc3(x)

class PolicyGradAgent(nnx.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        learning_rate: float = 1e-3,
        seed: int = 24
    ):
        self.rngs = nnx.Rngs(params=seed, sample=seed+1)
        self.policy = Policy(self.rngs, state_dim, action_dim, hidden_dim)
        self.optimizer = nnx.Optimizer(self.policy, optax.adam(learning_rate), wrt=nnx.Param)

    @nnx.jit
    def _sample_action(self, state: jax.Array) -> jax.Array:
        """Sample an action from the policy and advance the RNG stream."""
        return jax.random.categorical(self.rngs.sample(), self.policy(state))

    @nnx.jit
    def _greedy_action(self, state: jax.Array) -> jax.Array:
        """Most likely action under the policy. Leaves the RNG stream untouched."""
        return jnp.argmax(self.policy(state))

    def act(self, state, greedy=False):
        state = jnp.asarray(state, jnp.float32)
        if greedy:
            return int(self._greedy_action(state))
        return int(self._sample_action(state))
        
    @nnx.jit
    def update_weights(self, states, actions, discounted_returns):
        """
        Calculate loss and update policy weights.
        """
        def loss_fn(policy):
            logits = jax.vmap(policy)(states)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            chosen_log_prob = jnp.take_along_axis(log_probs, actions[:, None], axis=-1).squeeze(-1)
            return -(chosen_log_prob * discounted_returns).sum()
        loss, grads = nnx.value_and_grad(loss_fn)(self.policy)
        self.optimizer.update(self.policy, grads)
        return loss

def _pad_to_bucket(states, actions, discounted_returns, multiple: int = 64):
    """
    Pad one episode of transitions up to the next multiple of `multiple`.

    Padded rows carry a return of 0.0, so they contribute zero to the
    summed loss and to its gradient, which keeps the update identical to the unpadded
    one while letting `nnx.jit` see a small, fixed set of shapes instead of one per
    episode length.
    """
    n_steps = states.shape[0]
    bucket = max(multiple, -(-n_steps // multiple) * multiple)
    return (
        jnp.zeros((bucket, states.shape[1]), states.dtype).at[:n_steps].set(states),
        jnp.zeros((bucket,), actions.dtype).at[:n_steps].set(actions),
        jnp.zeros((bucket,), discounted_returns.dtype).at[:n_steps].set(discounted_returns),
    )

def reinforce(num_episodes: int = 300, max_steps: int = 500, gamma: float = 0.99, print_every: int = 20, learning_rate: float = 1e-3, seed: int = 24):
    # Env and Agent setup
    env = gym.make('CartPole-v1')
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    agent = PolicyGradAgent(state_dim, action_dim, hidden_dim=128, learning_rate=learning_rate, seed=seed)
    # Episode loop
    returns = []
    for episode_i in range(num_episodes):
        state, _ = env.reset(seed=seed if episode_i == 0 else None)
        rewards = []
        states = []
        actions = []
        # Generate episode
        for t in range(max_steps):
            action = agent.act(state)
            states.append(state)
            actions.append(action)
            next_state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                break
            state = next_state
        returns.append(sum(rewards))

        # Calculate discounted reward
        n_steps = len(rewards)
        discounted_returns = [0.0] * n_steps
        running_return = 0.0
        for t in reversed(range(n_steps)):
            running_return = rewards[t] + gamma * running_return
            discounted_returns[t] = running_return
        # Standardize returns
        discounted_returns = jnp.asarray(discounted_returns, dtype=jnp.float32)
        eps = np.finfo(np.float32).eps.item()
        return_std = discounted_returns.std()

        if n_steps > 1 and return_std > eps:
            standardized_returns = (discounted_returns - discounted_returns.mean()) / (return_std + eps)
            state_batch = jnp.asarray(states, dtype=jnp.float32)
            action_batch = jnp.asarray(actions, dtype=jnp.int32)
            state_batch, action_batch, standardized_returns = _pad_to_bucket(
                state_batch, action_batch, standardized_returns)
            agent.update_weights(state_batch, action_batch, standardized_returns)

        # Print periodically to track training
        if episode_i % print_every == 0:
            print("Episode {}\tAverage Score: {:.2f}".format(episode_i, np.mean(returns[-100:])))
    env.close()
    return agent, returns

def evaluate_agent(env, num_episodes, max_steps, agent, seed: int = 24):
    """
    Evaluate the agent in the given environment over num_episodes
    """
    episode_rewards = []
    for episode in range(num_episodes):
        state, _ = env.reset(seed=seed+episode)
        episode_reward = 0

        for t in range(max_steps):
            action = agent.act(state, greedy=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            if terminated or truncated:
                break
            state = next_state
        episode_rewards.append(episode_reward)
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)

    return mean_reward, std_reward

def save_params(agent, path="models/policy_gradient_params.npz"):
    flat = nnx.to_flat_state(nnx.state(agent.policy, nnx.Param))
    np.savez(path, **{"/".join(map(str, k)): np.asarray(v) for k, v in dict(flat).items()})

def load_params(path, state_dim=4, action_dim=2, hidden_dim=128, seed=0):
    agent = PolicyGradAgent(state_dim, action_dim, hidden_dim=hidden_dim, seed=seed)
    template = dict(nnx.to_flat_state(nnx.state(agent.policy, nnx.Param)))
    data = np.load(path)
    restored = nnx.from_flat_state({k: data["/".join(map(str, k))] for k in template})
    nnx.update(agent.policy, restored)
    return agent

if __name__=="__main__":
    agent, episode_returns = reinforce()
    save_params(agent)
    env = gym.make('CartPole-v1')
    mean_reward, std_reward = evaluate_agent(env, 50, 500, agent)
    env.close()
    print("Mean Reward: ", mean_reward)
    print("Standard Deviation: ", std_reward)