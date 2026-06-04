#fonction evaluation score sur partie
import torch
import numpy as np
import torch.nn.functional as F

def evaluate_policy_TRANS(shared_model, env, num_eval_episodes=10, config=None):
    shared_model.eval()
    device = next(shared_model.parameters()).device

    use_score = hasattr(shared_model, "score_embed")
    score_norm_factor = 10000.0 if config is None else config.get("score_norm_factor", 10000.0)

    with torch.no_grad():
        episode_rewards = []

        for _ in range(num_eval_episodes):
            state, info = env.reset()
            episode_reward = 0.0
            episode_score = 0.0
            done = False

            hx, cx = shared_model.init_memory(batch_size=1, device=device)

            while not done:
                x = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0) / 255.0

                if use_score:
                    normalized_score = episode_score / score_norm_factor
                    score_tensor = torch.tensor(
                        [normalized_score],
                        dtype=torch.float32,
                        device=device
                    )

                    _, policy_logits, next_hx, next_cx = shared_model(
                        x, hx, cx, score=score_tensor
                    )
                else:
                    _, policy_logits, next_hx, next_cx = shared_model(x, hx, cx)

                probs = F.softmax(policy_logits, dim=-1)
                action = torch.argmax(probs, dim=-1).item()

                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                episode_reward += reward
                episode_score += reward

                state = next_state
                hx = next_hx
                cx = next_cx

            episode_rewards.append(episode_reward)

        average_reward = np.mean(episode_rewards) if episode_rewards else 0.0

    shared_model.train()
    return average_reward

def evaluate_policy_LSTM(shared_model, env, num_eval_episodes=10, lstm_hidden_size=512):
    """
    Evaluates the performance of the trained shared policy.

    Args:
        shared_model: The trained shared network instance
        env: The Gymnasium environment to evaluate on.
        num_eval_episodes: The number of episodes to run for evaluation.
        lstm_hidden_size: The hidden size of the LSTM in the network.

    Returns:
        The average reward over the evaluation episodes.
    """
    # Set the network to evaluation mode
    shared_model.eval()

    # Disable gradient calculations
    with torch.no_grad():
        episode_rewards = []

        for _ in range(num_eval_episodes):
            # Reset the environment
            state, info = env.reset()
            episode_reward = 0.0
            done = False

            # Initialize SHARED LSTM hidden state and cell state to zeros for each episode
            hx = torch.zeros(1, lstm_hidden_size) # h_0
            cx = torch.zeros(1, lstm_hidden_size)  # c_0


            while not done:
                # Convert observation to tensor
                x = torch.tensor(state, dtype=torch.float32).unsqueeze(0)/255.0 # Add batch dimension

                # Pass through the SHARED network to get policy logits and next hidden state/cell state
                # We only need the policy logits for evaluation, but the forward pass returns all.
                _, policy_logits, next_hx, next_cx = shared_model(x, hx, cx)
                probs = F.softmax(policy_logits, dim=-1) # Use softmax on logits to get probabilities

                # Sample an action (greedy action for evaluation)
                # For evaluation, often the deterministic (most probable) action is taken
                action = torch.argmax(probs, dim=-1).item()

                # Take the action in the environment
                step_result = env.step(action)
                next_state, reward, terminated, truncated, info = step_result
                done = terminated or truncated

                # Accumulate reward
                episode_reward += reward

                # Update state and SHARED LSTM hidden state/cell state
                state = next_state
                hx = next_hx
                cx = next_cx


            # Store the total reward for the episode
            episode_rewards.append(episode_reward)

        # Calculate the average reward
        average_reward = np.mean(episode_rewards) if episode_rewards else 0.0

    # Set the network back to training mode
    shared_model.train()

    return average_reward

print("evaluate_policy definition updated to use the single shared network (A3CSharedLSTM).")