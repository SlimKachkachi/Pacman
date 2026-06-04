#fonction principale train_function

import os
import json
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

# =========================================================
# 1) OUTILS GÉNÉRAUX
# =========================================================

def build_atari_env(env_name):
    env = gym.make(
        env_name,
        frameskip=1,
        repeat_action_probability=0.25
    )
    env = AtariPreprocessing(
        env,
        frame_skip=4,
        grayscale_obs=True,
        scale_obs=False
    )
    env = FrameStackObservation(env, stack_size=4)
    return env


def clone_memory(hx, cx):
    hx = hx.clone() if torch.is_tensor(hx) else hx
    cx = cx.clone() if torch.is_tensor(cx) else cx
    return hx, cx


def detach_memory(hx, cx):
    hx = hx.detach() if torch.is_tensor(hx) else hx
    cx = cx.detach() if torch.is_tensor(cx) else cx
    return hx, cx


def select_params_to_log(model):
    keywords = (
        "conv.",
        "lstm.",
        "input_proj.",
        "pos_embedding",
        "transformer.",
        "actor_linear.",
        "critic_linear.",
    )

    selected = {}
    for name, param in model.named_parameters():
        if any(k in name for k in keywords):
            selected[name] = param

    if not selected:
        selected = {name: param for name, param in model.named_parameters()}

    return selected


# =========================================================
# 2) TOUT CE QUI CONCERNE LE STOCKAGE / LOGS / CHECKPOINTS
# =========================================================

import os

def setup_storage(config, start_frame=0, base_folder="checkpoints"):
    """
    Centralise toute la configuration liée :
    - aux logs
    - aux buffers
    - aux chemins de fichiers
    - aux intervalles
    - aux compteurs last_*_frame
    """
    enable_logging = config.get("enable_logging", True)

    store_metrics = enable_logging and config.get("store_metrics", True)
    store_gradients = enable_logging and config.get("store_gradients", True)
    store_outputs = enable_logging and config.get("store_outputs", True)
    store_evals = enable_logging and config.get("store_evals", True)

    # Nouveau : log dédié au debug fin des gradients du Transformer
    store_transformer_grad_debug = enable_logging and config.get("store_transformer_grad_debug", False)

    save_interval_frames = config.get("save_interval_frames", 500_000)
    log_interval_frames = config.get("log_interval_frames", 500_000)
    eval_interval_frames = config.get("eval_interval_frames", 1_000_000)
    num_eval_episodes = config.get("num_eval_episodes", 10)

    metrics_folder = os.path.join(base_folder, "metrics")
    gradient_folder = os.path.join(base_folder, "gradient_logs")
    output_folder = os.path.join(base_folder, "output_logs")
    eval_folder = os.path.join(base_folder, "eval_logs")
    transformer_grad_debug_folder = os.path.join(base_folder, "transformer_grad_debug")

    os.makedirs(base_folder, exist_ok=True)

    if store_metrics:
        os.makedirs(metrics_folder, exist_ok=True)
    if store_gradients:
        os.makedirs(gradient_folder, exist_ok=True)
    if store_outputs:
        os.makedirs(output_folder, exist_ok=True)
    if store_evals:
        os.makedirs(eval_folder, exist_ok=True)
    if store_transformer_grad_debug:
        os.makedirs(transformer_grad_debug_folder, exist_ok=True)

    storage = {
        "base_folder": base_folder,

        # options
        "enable_logging": enable_logging,
        "store_metrics": store_metrics,
        "store_gradients": store_gradients,
        "store_outputs": store_outputs,
        "store_evals": store_evals,
        "store_transformer_grad_debug": store_transformer_grad_debug,

        # intervalles
        "save_interval_frames": save_interval_frames,
        "log_interval_frames": log_interval_frames,
        "eval_interval_frames": eval_interval_frames,
        "num_eval_episodes": num_eval_episodes,

        # compteurs
        "last_save_frame": (start_frame // save_interval_frames) * save_interval_frames,
        "last_log_frame": (start_frame // log_interval_frames) * log_interval_frames,
        "last_eval_frame": (start_frame // eval_interval_frames) * eval_interval_frames,

        # chemins
        "metrics_log_path": os.path.join(metrics_folder, "metrics_continuous.jsonl") if store_metrics else None,
        "gradient_log_path": os.path.join(gradient_folder, "gradient_continuous.jsonl") if store_gradients else None,
        "output_log_path": os.path.join(output_folder, "output_continuous.jsonl") if store_outputs else None,
        "eval_log_path": os.path.join(eval_folder, "eval_continuous.jsonl") if store_evals else None,
        "transformer_grad_debug_log_path": (
            os.path.join(transformer_grad_debug_folder, "transformer_grad_debug_continuous.jsonl")
            if store_transformer_grad_debug else None
        ),

        # buffers
        "metrics_buffer": [],
        "gradient_buffer": [],
        "output_buffer": [],
        "eval_buffer": [],
        "transformer_grad_debug_buffer": [],
    }

    return storage


# =========================================================
# collecte pour log de quelques paramètres clés du modèle pour suivi des gradients
# =========================================================

def collect_transformer_grad_debug(shared_model, frame_count, iteration):
    """
    Construit une entrée de debug JSON pour quelques gradients clés du Transformer.
    À appeler après total_loss.backward() et avant optimizer.step().

    Retour :
        dict prêt à être ajouté dans un buffer JSONL
    """

    params_to_watch = [
        "input_proj.weight",
        "transformer.layers.0.self_attn.in_proj_weight",
        "transformer.layers.0.self_attn.out_proj.weight",
        "transformer.layers.0.linear1.weight",
        "transformer.layers.0.linear2.weight",
        "actor_linear.weight",
        "critic_linear.weight",
    ]

    named_params = dict(shared_model.named_parameters())

    entry = {
        "frame": frame_count,
        "iteration": iteration,
    }

    for name in params_to_watch:
        if name not in named_params:
            entry[f"{name}_exists"] = False
            continue

        param = named_params[name]
        entry[f"{name}_exists"] = True

        if param.grad is None:
            entry[f"{name}_grad_is_none"] = True
            entry[f"{name}_grad_mean"] = None
            entry[f"{name}_grad_std"] = None
            entry[f"{name}_grad_max_abs"] = None
            entry[f"{name}_grad_norm"] = None
            entry[f"{name}_grad_nonzero_ratio"] = None
            entry[f"{name}_grad_all_finite"] = None
            continue

        grad = param.grad.detach()

        entry[f"{name}_grad_is_none"] = False
        entry[f"{name}_grad_mean"] = grad.mean().item()
        entry[f"{name}_grad_std"] = grad.std().item() if grad.numel() > 1 else 0.0
        entry[f"{name}_grad_max_abs"] = grad.abs().max().item()
        entry[f"{name}_grad_norm"] = grad.norm().item()
        entry[f"{name}_grad_nonzero_ratio"] = (grad != 0).float().mean().item()
        entry[f"{name}_grad_all_finite"] = torch.isfinite(grad).all().item()

    return entry

# =========================================================
# log de quelques paramètres clés du modèle + écriture
# =========================================================

def log_selected_gradients_jsonl(shared_model, frame_count, iteration, log_path):
    """
    Log JSONL des gradients de quelques paramètres clés.
    À appeler après total_loss.backward() et avant optimizer.step().
    """

    params_to_watch = [
        "input_proj.weight",
        "transformer.layers.0.self_attn.in_proj_weight",
        "transformer.layers.0.self_attn.out_proj.weight",
        "transformer.layers.0.linear1.weight",
        "transformer.layers.0.linear2.weight",
        "actor_linear.weight",
        "critic_linear.weight",
    ]

    named_params = dict(shared_model.named_parameters())

    entry = {
        "frame": frame_count,
        "iteration": iteration,
    }

    for name in params_to_watch:
        if name not in named_params:
            entry[f"{name}__exists"] = False
            continue

        param = named_params[name]
        entry[f"{name}__exists"] = True

        if param.grad is None:
            entry[f"{name}__grad_is_none"] = True
            entry[f"{name}__grad_mean"] = None
            entry[f"{name}__grad_std"] = None
            entry[f"{name}__grad_max_abs"] = None
            entry[f"{name}__grad_norm"] = None
            entry[f"{name}__grad_nonzero_ratio"] = None
            continue

        grad = param.grad.detach()

        entry[f"{name}__grad_is_none"] = False
        entry[f"{name}__grad_mean"] = grad.mean().item()
        entry[f"{name}__grad_std"] = grad.std().item() if grad.numel() > 1 else 0.0
        entry[f"{name}__grad_max_abs"] = grad.abs().max().item()
        entry[f"{name}__grad_norm"] = grad.norm().item()
        entry[f"{name}__grad_nonzero_ratio"] = (grad != 0).float().mean().item()
        entry[f"{name}__grad_all_finite"] = torch.isfinite(grad).all().item()

    with open(log_path, "a") as f:
        f.write(json.dumps(entry) + "\n")


def append_jsonl(path, entries):
    if path is None or not entries:
        return

    with open(path, "a") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

def flush_storage_buffers(storage):
    """
    Flush final de tous les buffers à la fin de l'entraînement.
    """
    try:
        if storage["store_metrics"] and storage["metrics_buffer"]:
            with open(storage["metrics_log_path"], "a") as f:
                for entry in storage["metrics_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["metrics_buffer"] = []

        if storage["store_gradients"] and storage["gradient_buffer"]:
            with open(storage["gradient_log_path"], "a") as f:
                for entry in storage["gradient_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["gradient_buffer"] = []

        if storage["store_outputs"] and storage["output_buffer"]:
            with open(storage["output_log_path"], "a") as f:
                for entry in storage["output_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["output_buffer"] = []

        if storage["store_evals"] and storage["eval_buffer"]:
            with open(storage["eval_log_path"], "a") as f:
                for entry in storage["eval_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["eval_buffer"] = []

        if storage["store_transformer_grad_debug"] and storage["transformer_grad_debug_buffer"]:
            with open(storage["transformer_grad_debug_log_path"], "a") as f:
                for entry in storage["transformer_grad_debug_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["transformer_grad_debug_buffer"] = []

    except Exception as e:
        print(f"Erreur flush final des buffers: {e}")


def maybe_flush_logs(storage, frame_count):
    """
    Flush périodique des buffers de logs sur disque.
    """
    if frame_count < storage["last_log_frame"] + storage["log_interval_frames"]:
        return

    try:
        if storage["store_metrics"] and storage["metrics_buffer"]:
            with open(storage["metrics_log_path"], "a") as f:
                for entry in storage["metrics_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["metrics_buffer"] = []

        if storage["store_gradients"] and storage["gradient_buffer"]:
            with open(storage["gradient_log_path"], "a") as f:
                for entry in storage["gradient_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["gradient_buffer"] = []

        if storage["store_outputs"] and storage["output_buffer"]:
            with open(storage["output_log_path"], "a") as f:
                for entry in storage["output_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["output_buffer"] = []

        if storage["store_evals"] and storage["eval_buffer"]:
            with open(storage["eval_log_path"], "a") as f:
                for entry in storage["eval_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["eval_buffer"] = []

        if storage["store_transformer_grad_debug"] and storage["transformer_grad_debug_buffer"]:
            with open(storage["transformer_grad_debug_log_path"], "a") as f:
                for entry in storage["transformer_grad_debug_buffer"]:
                    f.write(json.dumps(entry) + "\n")
            storage["transformer_grad_debug_buffer"] = []

        storage["last_log_frame"] = frame_count

    except Exception as e:
        print(f"Erreur flush logs à frame {frame_count}: {e}")

def maybe_save_checkpoint(storage, model, optimizer, frame_count, final=False):
    if final:
        filename = f"shared_model_final_checkpoint_frame_{frame_count}.pth"
    else:
        filename = f"shared_model_checkpoint_frame_{frame_count}.pth"

    save_path = os.path.join(storage["base_folder"], filename)
    print("Trying to save checkpoint to:", save_path)

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "frame_count": frame_count,
    }, save_path)

    print("Checkpoint saved successfully")
    return save_path

# =========================================================
# ) fonctions décroissance par palier LR et entropy
# =========================================================

def linear_piecewise_value(frame_count, start_frame, start_value, mid_frame, mid_value, final_frame, final_value):
    if frame_count <= mid_frame:
        progress = (frame_count - start_frame) / (mid_frame - start_frame)
        progress = max(0.0, min(1.0, progress))
        return start_value * (1 - progress) + mid_value * progress

    progress = (frame_count - mid_frame) / (final_frame - mid_frame)
    progress = max(0.0, min(1.0, progress))
    return mid_value * (1 - progress) + final_value * progress

def get_lr_and_entropy_from_config(config, frame_count):
    lr = linear_piecewise_value(
        frame_count=frame_count,
        start_frame=0,
        start_value=config["lr"],
        mid_frame=config["lr_mid_frame"],
        mid_value=config["lr_mid_value"],
        final_frame=config["lr_final_frame"],
        final_value=config["lr_final_value"],
    )

    entropy_coef = linear_piecewise_value(
        frame_count=frame_count,
        start_frame=0,
        start_value=config["entropy_coef"],
        mid_frame=config["entropy_mid_frame"],
        mid_value=config["entropy_mid_value"],
        final_frame=config["entropy_final_frame"],
        final_value=config["entropy_final_value"],
    )

    return lr, entropy_coef

# =========================================================
# 3) FONCTION D'ENTRAÎNEMENT REFACTORÉE
# =========================================================

def train_function(config, shared_model, optimizer, evaluate_policy_fn, start_frame=0):
    """
    Version plus structurée :
    - les logs / buffers / chemins / checkpoints sont gérés par setup_storage()
    - compatible LSTM et Transformer si le modèle expose :
        init_memory(batch_size, device) -> (hx, cx)
        forward(x, hx, cx) -> value, policy_logits, hx, cx
    """
    device = next(shared_model.parameters()).device
    shared_model.train()

    # -------- Environnements --------
    try:
        env = build_atari_env(config["env"])
    except Exception as e:
        print(f"Erreur création environnement train : {e}")
        return None

    try:
        eval_env = build_atari_env(config["env"])
    except Exception as e:
        print(f"Erreur création environnement eval : {e}")
        eval_env = None

    if env.observation_space.shape != (4, 84, 84):
        print(f"Warning train obs shape: {env.observation_space.shape}")

    if eval_env and eval_env.observation_space.shape != (4, 84, 84):
        print(f"Warning eval obs shape: {eval_env.observation_space.shape}")

    # -------- Stockage / logs / sauvegardes --------
    storage = setup_storage(config, start_frame=start_frame, base_folder="checkpoints")
    classic_grad_params_to_log = select_params_to_log(shared_model) if storage["store_gradients"] else {}

    # -------- État initial --------
    state, info = env.reset()
    frame_count = start_frame
    iteration = 0
    episode_reward = 0.0

    recent_losses = deque(maxlen=config.get("loss_deque_size", 100)) #fifo des 100 dernières valeurs de loss
    max_frames = config.get("max_frames", config["min_frames"])

    # -------- Coefficients et accumulation --------
    #initial_entropy_coef = config.get("entropy_coef", 0.01)
    #min_entropy_coef = config.get("min_entropy_coef", 0.001)
    accumulation_steps = config.get("accumulation_steps", 1)

    batch_counter = 0
    accumulated_policy_loss = 0.0
    accumulated_value_loss = 0.0
    accumulated_entropy_loss = 0.0
    accumulated_total_loss = 0.0
    accumulated_batch_reward = 0.0
    accumulated_experience_length = 0

    # -------- Mémoire modèle --------
    hx, cx = shared_model.init_memory(batch_size=1, device=device)
    optimizer.zero_grad(set_to_none=True)

    try:
        while True:
            # =====================================================
            # A) ANNEALING
            # =====================================================
            #progress = min(1.0, frame_count / config["lr_anne_annealing_frames"])

            #for param_group in optimizer.param_groups:
            #    initial_lr = config.get("lr", 1e-4)
            #    min_lr = config.get("min_lr", 1e-5)
            #    param_group["lr"] = initial_lr * (1 - progress) + min_lr * progress

            #current_entropy_coef = initial_entropy_coef * (1 - progress) + min_entropy_coef * progress
            #current_entropy_coef = max(current_entropy_coef, min_entropy_coef)

            current_lr, current_entropy_coef = get_lr_and_entropy_from_config(
                config,
                frame_count
                )
            
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
            # =====================================================
            # B) COLLECTE D'UN ROLLOUT DE LONGUEUR t_max
            # =====================================================
            logps_full_dist = []
            values = []
            rewards = []
            entropies = []
            batch_actions = []
            batch_reward = 0.0
            done = False

            current_hx, current_cx = clone_memory(hx, cx)

            for _ in range(config["t_max"]):
                x = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)/255.0

                value, policy_logits, next_hx, next_cx = shared_model(x, current_hx, current_cx)
                current_hx, current_cx = next_hx, next_cx

                #contrôle sécurité sur valeurs sorties logit de l'actor / vérification aucune valeur NA ou -inf ou +inf
                if not torch.isfinite(policy_logits).all():
                    print(f"policy_logits invalide à l'itération {iteration}, frame {frame_count}")
                    done = True
                    reward = 0.0
                    break

                #2ieme niv de contrôle sur la partie proba
                probs = F.softmax(policy_logits, dim=-1)
                if not torch.isfinite(probs).all():
                    print(f"probs invalide à l'itération {iteration}, frame {frame_count}")
                    done = True
                    reward = 0.0
                    break

                logp = F.log_softmax(policy_logits, dim=-1) #pour la loss de la politique logπ(at∣st)
                action = probs.multinomial(num_samples=1).item()
                batch_actions.append(action)

                try:
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                except Exception as e:
                    print(f"Erreur env.step à frame {frame_count}: {e}")
                    state, info = env.reset()
                    episode_reward = 0.0
                    episode_score = 0.0
                    reward = 0.0
                    done = True

                frame_count += 1
                batch_reward += reward
                episode_reward += reward

                logps_full_dist.append(logp.squeeze(0))
                values.append(value)
                #rewards.append(np.sign(reward)) #reward clippé
                #rewards.append(reward) #reward brut
                #rewards.append(np.clip(reward,-1,1))
                rewards.append(np.clip(reward / 10.0, -5.0, 5.0))
                entropies.append(-(logp * probs).sum())

                if not done:
                    state = next_state
                else:
                    episode_reward = 0.0
                    state, info = env.reset()
                    hx, cx = shared_model.init_memory(batch_size=1, device=device)
                    break

            # =====================================================
            # C) BOOTSTRAP
            # =====================================================
            if done:
                R = torch.zeros(1, device=device)
            else:
                x_next = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)/255.0
                with torch.no_grad():
                    detached_hx, detached_cx = detach_memory(current_hx, current_cx)
                    v_next, _, _, _ = shared_model(x_next, detached_hx, detached_cx)
                R = v_next.detach().squeeze()
                hx, cx = detach_memory(current_hx, current_cx)

            experience_length = len(rewards)
            if experience_length == 0:
                iteration += 1
                continue

            # =====================================================
            # D) CALCUL DES PERTES
            # =====================================================
            rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=device)
            values_tensor = torch.stack(values).view(-1)
            logps_full_dist_tensor = torch.stack(logps_full_dist)
            entropies_tensor = torch.stack(entropies)

            R_scalar = R.item() if R.numel() > 0 else 0.0
            returns_tensor = torch.zeros_like(rewards_tensor)

            for i in reversed(range(experience_length)):
                R_scalar = rewards_tensor[i].item() + config["gamma"] * R_scalar
                returns_tensor[i] = R_scalar

            adv = returns_tensor - values_tensor
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            value_loss = F.mse_loss(values_tensor, returns_tensor.detach()) * config["value_loss_coef"]

            actions_tensor = torch.as_tensor(
                batch_actions,
                dtype=torch.long,
                device=device
            ).unsqueeze(1)

            logps_taken_actions = logps_full_dist_tensor.gather(1, actions_tensor).squeeze(1)
            policy_loss = -(logps_taken_actions * adv.detach()).mean()
            entropy_loss = current_entropy_coef * entropies_tensor.mean()

            total_loss = policy_loss + value_loss - entropy_loss

            # =====================================================
            # E) ACCUMULATION DE GRADIENTS
            # =====================================================
            if torch.isfinite(total_loss).all():
                accumulated_policy_loss += policy_loss.item()
                accumulated_value_loss += value_loss.item()
                accumulated_entropy_loss += entropy_loss.item()
                accumulated_total_loss += total_loss.item()
                accumulated_batch_reward += batch_reward
                accumulated_experience_length += experience_length
                batch_counter += 1

                total_loss.backward()
                if storage["store_transformer_grad_debug"]:
                    grad_debug_entry = collect_transformer_grad_debug(
                    shared_model=shared_model,
                    frame_count=frame_count,
                    iteration=iteration
                    )
                    storage["transformer_grad_debug_buffer"].append(grad_debug_entry)
            else:
                print(f"Total loss invalide à l'itération {iteration}, frame {frame_count}")

            # =====================================================
            # F) UPDATE OPTIMISATEUR
            # =====================================================
            if batch_counter >= accumulation_steps:
                trainable_params = [
                    p for p in shared_model.parameters()
                    if p.requires_grad and p.grad is not None
                ]

                if trainable_params:
                    torch.nn.utils.clip_grad_norm_(trainable_params, config["clip_norm"])

                # ----- gradient logging -----
                if storage["store_gradients"]:
                    grad_entry = {"frame": frame_count, "iteration": iteration}
                    found = False

                    for name, param in classic_grad_params_to_log.items():
                        if param.grad is not None and torch.isfinite(param.grad).all():
                            grad = param.grad.data
                            grad_entry[f"{name}_mean"] = grad.mean().item()
                            grad_entry[f"{name}_std"] = grad.std().item() if grad.numel() > 1 else 0.0
                            grad_entry[f"{name}_max_abs"] = grad.abs().max().item()
                            found = True

                    if found:
                        storage["gradient_buffer"].append(grad_entry)

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                avg_policy_loss = accumulated_policy_loss / batch_counter
                avg_value_loss = accumulated_value_loss / batch_counter
                avg_entropy_loss = accumulated_entropy_loss / batch_counter
                avg_total_loss = accumulated_total_loss / batch_counter
                avg_batch_reward = accumulated_batch_reward / batch_counter

                if storage["store_metrics"]:
                    storage["metrics_buffer"].append({
                        "iteration": iteration,
                        "frame": frame_count,
                        "policy_loss": avg_policy_loss,
                        "value_loss": avg_value_loss,
                        "entropy_loss": avg_entropy_loss,
                        "total_loss": avg_total_loss,
                        "batch_reward": avg_batch_reward,
                        "frames_in_update": accumulated_experience_length,
                    })

                if np.isfinite(avg_total_loss):
                    recent_losses.append(avg_total_loss)

                accumulated_policy_loss = 0.0
                accumulated_value_loss = 0.0
                accumulated_entropy_loss = 0.0
                accumulated_total_loss = 0.0
                accumulated_batch_reward = 0.0
                accumulated_experience_length = 0
                batch_counter = 0

            # =====================================================
            # G) OUTPUT LOGGING
            # =====================================================
            if storage["store_outputs"]:
                if logps_full_dist_tensor.numel() > 0 and batch_actions:
                    first_step_logp = logps_full_dist_tensor[0]
                    first_step_probs = torch.exp(first_step_logp)
            
                    log_prob_taken_action_first_step = first_step_logp[batch_actions[0]]
                    policy_prob_taken_action = torch.exp(log_prob_taken_action_first_step).item()
            
                    predicted_action_prob_max = first_step_probs.max().item()
                    predicted_action_argmax = torch.argmax(first_step_probs).item()
                else:
                    policy_prob_taken_action = float("nan")
                    predicted_action_prob_max = float("nan")
                    predicted_action_argmax = -1
            
                storage["output_buffer"].append({
                    "frame": frame_count,
                    "iteration": iteration,
                    "policy_prob_taken_action": policy_prob_taken_action,
                    "predicted_value": values_tensor[0].item() if values_tensor.numel() > 0 else float("nan"),
                    "calculated_return": returns_tensor[0].item() if returns_tensor.numel() > 0 else float("nan"),
                    "calculated_advantage": adv[0].item() if adv.numel() > 0 else float("nan"),
                    "predicted_action_prob_max": predicted_action_prob_max,
                    "predicted_action_argmax": predicted_action_argmax,
                    "action_taken": batch_actions[0] if batch_actions else -1,
                    "batch_reward": batch_reward,
                })

            # =====================================================
            # H) ÉVALUATION PÉRIODIQUE
            # =====================================================
            if (
                eval_env is not None
                and frame_count >= storage["last_eval_frame"] + storage["eval_interval_frames"]
            ):
                #print(f"\n--- Évaluation à frame {frame_count} ---")
                print(
                f"\n--- Évaluation à frame {frame_count} --- "
                f"| LR: {current_lr:.2e} "
                f"| Entropy: {current_entropy_coef:.4f}"
                )
                avg_eval_reward = evaluate_policy_fn(
                    shared_model,
                    eval_env,
                    storage["num_eval_episodes"]
                )
                print(f"Reward moyen éval: {avg_eval_reward:.2f}")

                if storage["store_evals"]:
                    storage["eval_buffer"].append({
                        "frame": frame_count,
                        "iteration": iteration,
                        "average_reward": avg_eval_reward,
                        "num_eval_episodes": storage["num_eval_episodes"],
                    })

                storage["last_eval_frame"] = frame_count

            # =====================================================
            # I) FLUSH LOGS ET CHECKPOINTS
            # =====================================================
            maybe_flush_logs(storage, frame_count)

            if frame_count >= storage["last_save_frame"] + storage["save_interval_frames"]:
                save_path=maybe_save_checkpoint(storage, shared_model, optimizer, frame_count, final=False)
                storage["last_save_frame"] = frame_count
                print(f"Checkpoint sauvegardé à frame {frame_count}")
                print(f"Checkpoint sauvegardé : {save_path}")

            # =====================================================
            # J) CONDITIONS D'ARRÊT
            # =====================================================
            if (
                frame_count >= config["min_frames"]
                and len(recent_losses) == recent_losses.maxlen
                and not any(np.isnan(l) for l in recent_losses)
                and (sum(recent_losses) / len(recent_losses)) < config["loss_threshold"]
            ):
                print(
                    f"Stopping: loss moyenne récente "
                    f"{sum(recent_losses)/len(recent_losses):.4f} < {config['loss_threshold']}"
                )
                maybe_save_checkpoint(storage, shared_model, optimizer, frame_count, final=True)
                break

            if frame_count >= max_frames:
                print(f"Stopping: max_frames={max_frames} atteint")
                maybe_save_checkpoint(storage, shared_model, optimizer, frame_count, final=True)
                break

            iteration += 1

    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()
        flush_storage_buffers(storage)

    return {
        "metrics_log_path": storage["metrics_log_path"],
        "gradient_log_path": storage["gradient_log_path"],
        "output_log_path": storage["output_log_path"],
        "eval_log_path": storage["eval_log_path"],
        "final_frame_count": frame_count,
    }


def train_function_score(config, shared_model, optimizer, evaluate_policy_fn, start_frame=0):
    """
    Version plus structurée :
    - les logs / buffers / chemins / checkpoints sont gérés par setup_storage()
    - compatible LSTM et Transformer si le modèle expose :
        init_memory(batch_size, device) -> (hx, cx)
        forward(x, hx, cx) -> value, policy_logits, hx, cx
    """
    device = next(shared_model.parameters()).device
    shared_model.train()

    # -------- Environnements --------
    try:
        env = build_atari_env(config["env"])
    except Exception as e:
        print(f"Erreur création environnement train : {e}")
        return None

    try:
        eval_env = build_atari_env(config["env"])
    except Exception as e:
        print(f"Erreur création environnement eval : {e}")
        eval_env = None

    if env.observation_space.shape != (4, 84, 84):
        print(f"Warning train obs shape: {env.observation_space.shape}")

    if eval_env and eval_env.observation_space.shape != (4, 84, 84):
        print(f"Warning eval obs shape: {eval_env.observation_space.shape}")

    # -------- Stockage / logs / sauvegardes --------
    storage = setup_storage(config, start_frame=start_frame, base_folder="checkpoints")
    classic_grad_params_to_log = select_params_to_log(shared_model) if storage["store_gradients"] else {}

    # -------- État initial --------
    state, info = env.reset()
    frame_count = start_frame
    iteration = 0
    episode_reward = 0.0
    episode_score = 0.0

    recent_losses = deque(maxlen=config.get("loss_deque_size", 100)) #fifo des 100 dernières valeurs de loss
    max_frames = config.get("max_frames", config["min_frames"])

    # -------- Coefficients et accumulation --------
    #initial_entropy_coef = config.get("entropy_coef", 0.01)
    #min_entropy_coef = config.get("min_entropy_coef", 0.001)
    accumulation_steps = config.get("accumulation_steps", 1)

    batch_counter = 0
    accumulated_policy_loss = 0.0
    accumulated_value_loss = 0.0
    accumulated_entropy_loss = 0.0
    accumulated_total_loss = 0.0
    accumulated_batch_reward = 0.0
    accumulated_experience_length = 0

    # -------- Mémoire modèle --------
    hx, cx = shared_model.init_memory(batch_size=1, device=device)
    optimizer.zero_grad(set_to_none=True)

    try:
        while True:
            # =====================================================
            # A) ANNEALING
            # =====================================================
            #progress = min(1.0, frame_count / config["lr_anne_annealing_frames"])

            #for param_group in optimizer.param_groups:
            #    initial_lr = config.get("lr", 1e-4)
            #    min_lr = config.get("min_lr", 1e-5)
            #    param_group["lr"] = initial_lr * (1 - progress) + min_lr * progress

            #current_entropy_coef = initial_entropy_coef * (1 - progress) + min_entropy_coef * progress
            #current_entropy_coef = max(current_entropy_coef, min_entropy_coef)

            current_lr, current_entropy_coef = get_lr_and_entropy_from_config(
                config,
                frame_count
                )
            
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr
            # =====================================================
            # B) COLLECTE D'UN ROLLOUT DE LONGUEUR t_max
            # =====================================================
            logps_full_dist = []
            values = []
            rewards = []
            entropies = []
            batch_actions = []
            batch_reward = 0.0
            done = False

            current_hx, current_cx = clone_memory(hx, cx)

            for _ in range(config["t_max"]):
                x = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)/255.0

                normalized_score = episode_score / config.get("score_norm_factor", 10000.0)
                score_tensor = torch.tensor(
                    [normalized_score],
                    dtype=torch.float32,
                    device=device
                )
                
                value, policy_logits, next_hx, next_cx = shared_model(
                    x,
                    current_hx,
                    current_cx,
                    score=score_tensor
)
                current_hx, current_cx = next_hx, next_cx

                #contrôle sécurité sur valeurs sorties logit de l'actor / vérification aucune valeur NA ou -inf ou +inf
                if not torch.isfinite(policy_logits).all():
                    print(f"policy_logits invalide à l'itération {iteration}, frame {frame_count}")
                    done = True
                    reward = 0.0
                    break

                #2ieme niv de contrôle sur la partie proba
                probs = F.softmax(policy_logits, dim=-1)
                if not torch.isfinite(probs).all():
                    print(f"probs invalide à l'itération {iteration}, frame {frame_count}")
                    done = True
                    reward = 0.0
                    break

                logp = F.log_softmax(policy_logits, dim=-1) #pour la loss de la politique logπ(at∣st)
                action = probs.multinomial(num_samples=1).item()
                batch_actions.append(action)

                try:
                    next_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                except Exception as e:
                    print(f"Erreur env.step à frame {frame_count}: {e}")
                    state, info = env.reset()
                    reward = 0.0
                    done = True

                frame_count += 1
                batch_reward += reward
                episode_reward += reward
                episode_score += reward

                logps_full_dist.append(logp.squeeze(0))
                values.append(value)
                #rewards.append(np.sign(reward)) #reward clippé
                #rewards.append(reward) #reward brut
                #rewards.append(np.clip(reward,-1,1))
                rewards.append(np.clip(reward / 10.0, -5.0, 5.0))
                entropies.append(-(logp * probs).sum())

                if not done:
                    state = next_state
                else:
                    episode_reward = 0.0
                    episode_score = 0.0
                    state, info = env.reset()
                    hx, cx = shared_model.init_memory(batch_size=1, device=device)
                    break

            # =====================================================
            # C) BOOTSTRAP
            # =====================================================
            if done:
                R = torch.zeros(1, device=device)
            else:
                x_next = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)/255.0
                normalized_score = episode_score / config.get("score_norm_factor", 10000.0)
                score_tensor = torch.tensor(
                    [normalized_score],
                    dtype=torch.float32,
                    device=device
                )
                
                with torch.no_grad():
                    detached_hx, detached_cx = detach_memory(current_hx, current_cx)
                    v_next, _, _, _ = shared_model(
                        x_next,
                        detached_hx,
                        detached_cx,
                        score=score_tensor
                    )

                R = v_next.detach().squeeze()
                hx, cx = detach_memory(current_hx, current_cx)
           
            experience_length = len(rewards)
            if experience_length == 0:
                iteration += 1
                continue

            # =====================================================
            # D) CALCUL DES PERTES
            # =====================================================
            rewards_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=device)
            values_tensor = torch.stack(values).view(-1)
            logps_full_dist_tensor = torch.stack(logps_full_dist)
            entropies_tensor = torch.stack(entropies)

            R_scalar = R.item() if R.numel() > 0 else 0.0
            returns_tensor = torch.zeros_like(rewards_tensor)

            for i in reversed(range(experience_length)):
                R_scalar = rewards_tensor[i].item() + config["gamma"] * R_scalar
                returns_tensor[i] = R_scalar

            adv = returns_tensor - values_tensor
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            value_loss = F.mse_loss(values_tensor, returns_tensor.detach()) * config["value_loss_coef"]

            actions_tensor = torch.as_tensor(
                batch_actions,
                dtype=torch.long,
                device=device
            ).unsqueeze(1)

            logps_taken_actions = logps_full_dist_tensor.gather(1, actions_tensor).squeeze(1)
            policy_loss = -(logps_taken_actions * adv.detach()).mean()
            entropy_loss = current_entropy_coef * entropies_tensor.mean()

            total_loss = policy_loss + value_loss - entropy_loss

            # =====================================================
            # E) ACCUMULATION DE GRADIENTS
            # =====================================================
            if torch.isfinite(total_loss).all():
                accumulated_policy_loss += policy_loss.item()
                accumulated_value_loss += value_loss.item()
                accumulated_entropy_loss += entropy_loss.item()
                accumulated_total_loss += total_loss.item()
                accumulated_batch_reward += batch_reward
                accumulated_experience_length += experience_length
                batch_counter += 1

                total_loss.backward()
                if storage["store_transformer_grad_debug"]:
                    grad_debug_entry = collect_transformer_grad_debug(
                    shared_model=shared_model,
                    frame_count=frame_count,
                    iteration=iteration
                    )
                    storage["transformer_grad_debug_buffer"].append(grad_debug_entry)
            else:
                print(f"Total loss invalide à l'itération {iteration}, frame {frame_count}")

            # =====================================================
            # F) UPDATE OPTIMISATEUR
            # =====================================================
            if batch_counter >= accumulation_steps:
                trainable_params = [
                    p for p in shared_model.parameters()
                    if p.requires_grad and p.grad is not None
                ]

                if trainable_params:
                    torch.nn.utils.clip_grad_norm_(trainable_params, config["clip_norm"])

                # ----- gradient logging -----
                if storage["store_gradients"]:
                    grad_entry = {"frame": frame_count, "iteration": iteration}
                    found = False

                    for name, param in classic_grad_params_to_log.items():
                        if param.grad is not None and torch.isfinite(param.grad).all():
                            grad = param.grad.data
                            grad_entry[f"{name}_mean"] = grad.mean().item()
                            grad_entry[f"{name}_std"] = grad.std().item() if grad.numel() > 1 else 0.0
                            grad_entry[f"{name}_max_abs"] = grad.abs().max().item()
                            found = True

                    if found:
                        storage["gradient_buffer"].append(grad_entry)

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                avg_policy_loss = accumulated_policy_loss / batch_counter
                avg_value_loss = accumulated_value_loss / batch_counter
                avg_entropy_loss = accumulated_entropy_loss / batch_counter
                avg_total_loss = accumulated_total_loss / batch_counter
                avg_batch_reward = accumulated_batch_reward / batch_counter

                if storage["store_metrics"]:
                    storage["metrics_buffer"].append({
                        "iteration": iteration,
                        "frame": frame_count,
                        "policy_loss": avg_policy_loss,
                        "value_loss": avg_value_loss,
                        "entropy_loss": avg_entropy_loss,
                        "total_loss": avg_total_loss,
                        "batch_reward": avg_batch_reward,
                        "frames_in_update": accumulated_experience_length,
                    })

                if np.isfinite(avg_total_loss):
                    recent_losses.append(avg_total_loss)

                accumulated_policy_loss = 0.0
                accumulated_value_loss = 0.0
                accumulated_entropy_loss = 0.0
                accumulated_total_loss = 0.0
                accumulated_batch_reward = 0.0
                accumulated_experience_length = 0
                batch_counter = 0

            # =====================================================
            # G) OUTPUT LOGGING
            # =====================================================
            if storage["store_outputs"]:
                if logps_full_dist_tensor.numel() > 0 and batch_actions:
                    first_step_logp = logps_full_dist_tensor[0]
                    first_step_probs = torch.exp(first_step_logp)
            
                    log_prob_taken_action_first_step = first_step_logp[batch_actions[0]]
                    policy_prob_taken_action = torch.exp(log_prob_taken_action_first_step).item()
            
                    predicted_action_prob_max = first_step_probs.max().item()
                    predicted_action_argmax = torch.argmax(first_step_probs).item()
                else:
                    policy_prob_taken_action = float("nan")
                    predicted_action_prob_max = float("nan")
                    predicted_action_argmax = -1
            
                storage["output_buffer"].append({
                    "frame": frame_count,
                    "iteration": iteration,
                    "policy_prob_taken_action": policy_prob_taken_action,
                    "predicted_value": values_tensor[0].item() if values_tensor.numel() > 0 else float("nan"),
                    "calculated_return": returns_tensor[0].item() if returns_tensor.numel() > 0 else float("nan"),
                    "calculated_advantage": adv[0].item() if adv.numel() > 0 else float("nan"),
                    "predicted_action_prob_max": predicted_action_prob_max,
                    "predicted_action_argmax": predicted_action_argmax,
                    "action_taken": batch_actions[0] if batch_actions else -1,
                    "batch_reward": batch_reward,
                })

            # =====================================================
            # H) ÉVALUATION PÉRIODIQUE
            # =====================================================
            if (
                eval_env is not None
                and frame_count >= storage["last_eval_frame"] + storage["eval_interval_frames"]
            ):
                #print(f"\n--- Évaluation à frame {frame_count} ---")
                print(
                f"\n--- Évaluation à frame {frame_count} --- "
                f"| LR: {current_lr:.2e} "
                f"| Entropy: {current_entropy_coef:.4f}"
                )
                avg_eval_reward = evaluate_policy_fn(
                    shared_model,
                    eval_env,
                    storage["num_eval_episodes"],
                )
                print(f"Reward moyen éval: {avg_eval_reward:.2f}")

                if storage["store_evals"]:
                    storage["eval_buffer"].append({
                        "frame": frame_count,
                        "iteration": iteration,
                        "average_reward": avg_eval_reward,
                        "num_eval_episodes": storage["num_eval_episodes"],
                    })

                storage["last_eval_frame"] = frame_count

            # =====================================================
            # I) FLUSH LOGS ET CHECKPOINTS
            # =====================================================
            maybe_flush_logs(storage, frame_count)

            if frame_count >= storage["last_save_frame"] + storage["save_interval_frames"]:
                save_path=maybe_save_checkpoint(storage, shared_model, optimizer, frame_count, final=False)
                storage["last_save_frame"] = frame_count
                print(f"Checkpoint sauvegardé à frame {frame_count}")
                print(f"Checkpoint sauvegardé : {save_path}")

            # =====================================================
            # J) CONDITIONS D'ARRÊT
            # =====================================================
            if (
                frame_count >= config["min_frames"]
                and len(recent_losses) == recent_losses.maxlen
                and not any(np.isnan(l) for l in recent_losses)
                and (sum(recent_losses) / len(recent_losses)) < config["loss_threshold"]
            ):
                print(
                    f"Stopping: loss moyenne récente "
                    f"{sum(recent_losses)/len(recent_losses):.4f} < {config['loss_threshold']}"
                )
                maybe_save_checkpoint(storage, shared_model, optimizer, frame_count, final=True)
                break

            if frame_count >= max_frames:
                print(f"Stopping: max_frames={max_frames} atteint")
                maybe_save_checkpoint(storage, shared_model, optimizer, frame_count, final=True)
                break

            iteration += 1

    finally:
        env.close()
        if eval_env is not None:
            eval_env.close()
        flush_storage_buffers(storage)

    return {
        "metrics_log_path": storage["metrics_log_path"],
        "gradient_log_path": storage["gradient_log_path"],
        "output_log_path": storage["output_log_path"],
        "eval_log_path": storage["eval_log_path"],
        "final_frame_count": frame_count,
    }

def train_function_mini(config, shared_model, optimizer, start_frame=0):
    """
    Version minimale fidèle à la version originale :
    - pas de logs
    - pas de checkpoints
    - pas de contrôles numériques
    - pas d'évaluation périodique

    Compatible LSTM et Transformer si le modèle expose :
        init_memory(batch_size, device) -> (hx, cx)
        forward(x, hx, cx) -> value, policy_logits, hx, cx
    """

    device = next(shared_model.parameters()).device
    shared_model.train()

    env = make_env(config["env"])

    state, info = env.reset()
    frame_count = start_frame
    iteration = 0
    episode_reward = 0.0

    # --- Entropy Coefficient Annealing Setup ---
    #initial_entropy_coef = config.get("entropy_coef", 0.01)
    #entropy_annealing_frames = config.get("lr_anne_annealing_frames", 2_000_000)
    #min_entropy_coef = config.get("min_entropy_coef", 0.001)

    # --- Shared memory state ---
    hx, cx = shared_model.init_memory(batch_size=1, device=device)

    # --- Gradient accumulation setup ---
    accumulation_steps = config.get("accumulation_steps", 1)
    batch_counter = 0

    accumulated_policy_loss = 0.0
    accumulated_value_loss = 0.0
    accumulated_entropy_loss = 0.0
    accumulated_total_loss = 0.0
    accumulated_batch_reward = 0.0
    accumulated_experience_length = 0

    optimizer.zero_grad()

    max_frames = config.get("max_frames", config["min_frames"])

    while frame_count < max_frames:
        # -------------------------------------------------
        # 1) Annealing learning rate
        # -------------------------------------------------
        progress = min(1.0, frame_count / config["lr_anne_annealing_frames"])

        for param_group in optimizer.param_groups:
            initial_lr = config.get("lr", 1e-4)
            min_lr = config.get("min_lr", 1e-5)
            param_group["lr"] = initial_lr * (1 - progress) + min_lr * progress

        # -------------------------------------------------
        # 2) Annealing coefficient d'entropie
        # -------------------------------------------------
        current_entropy_coef = initial_entropy_coef * (1 - progress) + min_entropy_coef * progress
        current_entropy_coef = max(current_entropy_coef, min_entropy_coef)

        # -------------------------------------------------
        # 3) Collecte d'un rollout de longueur t_max
        # -------------------------------------------------
        logps_full_dist, values, rewards, entropies = [], [], [], []
        batch_actions = []
        batch_reward = 0.0
        done = False

        current_hx = hx.clone() if torch.is_tensor(hx) else hx
        current_cx = cx.clone() if torch.is_tensor(cx) else cx

        for _ in range(config["t_max"]):
            x = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)/255.0

            value, policy_logits, next_hx, next_cx = shared_model(x, current_hx, current_cx)

            current_hx = next_hx
            current_cx = next_cx

            probs = F.softmax(policy_logits, dim=-1)
            logp = F.log_softmax(policy_logits, dim=-1)

            action = probs.multinomial(num_samples=1).item()
            batch_actions.append(action)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            frame_count += 1
            batch_reward += reward
            episode_reward += reward

            logps_full_dist.append(logp.squeeze(0))
            values.append(value)

            clipped_reward = np.sign(reward)
            rewards.append(clipped_reward)

            entropies.append(-(logp * probs).sum())
            state = next_state

            if done:
                episode_reward = 0.0
                state, info = env.reset()

                hx, cx = shared_model.init_memory(batch_size=1, device=device)
                current_hx = hx
                current_cx = cx
                break

        # -------------------------------------------------
        # 4) Bootstrap
        # -------------------------------------------------
        if done:
            R = torch.zeros(1, device=device)
        else:
            x_next = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                v_next, _, _, _ = shared_model(
                    x_next,
                    current_hx.detach() if torch.is_tensor(current_hx) else current_hx,
                    current_cx.detach() if torch.is_tensor(current_cx) else current_cx,
                )
            R = v_next.detach().squeeze()

            hx = current_hx.detach() if torch.is_tensor(current_hx) else current_hx
            cx = current_cx.detach() if torch.is_tensor(current_cx) else current_cx

        # -------------------------------------------------
        # 5) Si rollout vide, on saute
        # -------------------------------------------------
        experience_length = len(rewards)
        if experience_length == 0:
            iteration += 1
            continue

        # -------------------------------------------------
        # 6) Mise en tenseurs
        # -------------------------------------------------
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        values_tensor = torch.stack(values).view(-1)
        logps_full_dist_tensor = torch.stack(logps_full_dist)
        entropies_tensor = torch.stack(entropies)

        # -------------------------------------------------
        # 7) Calcul des returns 
        # -------------------------------------------------
        R_scalar = R.item() if R.numel() == 1 else R.squeeze().item() if R.numel() > 0 else 0.0

        returns_tensor = torch.zeros_like(rewards_tensor)
        for i in reversed(range(experience_length)):
            R_scalar = rewards_tensor[i].item() + config["gamma"] * R_scalar
            returns_tensor[i] = R_scalar

        # -------------------------------------------------
        # 8) Advantage
        # -------------------------------------------------
        adv = returns_tensor - values_tensor

        if adv.numel() > 1:
            adv_mean = adv.mean()
            adv_std = adv.std() + 1e-8
            adv = (adv - adv_mean) / adv_std

        # -------------------------------------------------
        # 9) Loss critic
        # -------------------------------------------------
        value_loss = F.mse_loss(values_tensor, returns_tensor.detach()) * config["value_loss_coef"]

        # -------------------------------------------------
        # 10) Loss actor
        # -------------------------------------------------
        actions_tensor = torch.tensor(batch_actions, device=device).unsqueeze(1).long()
        logps_taken_actions = logps_full_dist_tensor.gather(1, actions_tensor).squeeze(1)

        policy_loss = -(logps_taken_actions * adv.detach()).mean()

        # -------------------------------------------------
        # 11) Entropie
        # -------------------------------------------------
        entropy_loss = current_entropy_coef * entropies_tensor.mean()

        # -------------------------------------------------
        # 12) Loss totale
        # -------------------------------------------------
        total_loss = policy_loss + value_loss - entropy_loss

        # -------------------------------------------------
        # 13) Accumulation de gradients
        # -------------------------------------------------
        accumulated_policy_loss += policy_loss.item()
        accumulated_value_loss += value_loss.item()
        accumulated_entropy_loss += entropy_loss.item()
        accumulated_total_loss += total_loss.item()
        accumulated_batch_reward += batch_reward
        accumulated_experience_length += experience_length
        batch_counter += 1

        total_loss.backward()

        # -------------------------------------------------
        # 14) Update optimiseur quand accumulation_steps atteint
        # -------------------------------------------------
        if batch_counter >= accumulation_steps:
            all_trainable_params_with_grad = [
                p for p in shared_model.parameters()
                if p.requires_grad and p.grad is not None
            ]

            if all_trainable_params_with_grad:
                torch.nn.utils.clip_grad_norm_(all_trainable_params_with_grad, config["clip_norm"])

            optimizer.step()
            optimizer.zero_grad()

            accumulated_policy_loss = 0.0
            accumulated_value_loss = 0.0
            accumulated_entropy_loss = 0.0
            accumulated_total_loss = 0.0
            accumulated_batch_reward = 0.0
            accumulated_experience_length = 0
            batch_counter = 0

        iteration += 1

    env.close()
    return shared_model