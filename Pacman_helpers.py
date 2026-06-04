#helpers

import os
import glob
import gymnasium as gym
import torch
import torch.optim as optim
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from A3C_transformer import A3CSharedLSTM, A3CSharedTransformer,A3CSharedTransformerScore
from Pacman_train import train_function,train_function_score, get_lr_and_entropy_from_config, train_function_mini
from Pacman_eval import evaluate_policy_TRANS, evaluate_policy_LSTM
# =========================================================
# 1) Helper : création d'un env Atari prétraité
# =========================================================

def make_env(env_name):
    env = gym.make(
        env_name,
        frameskip=1,
        repeat_action_probability=0.0
    )
    env = AtariPreprocessing(
        env,
        frame_skip=4,
        grayscale_obs=True,
        scale_obs=False
    )
    env = FrameStackObservation(env, stack_size=4)
    return env


# =========================================================
# 2) Récupération des dimensions de l'environnement
# =========================================================

def get_env_specs(config):
    temp_env = None
    try:
        temp_env = make_env(config["env"])
        n_actions = temp_env.action_space.n
        num_inputs = temp_env.observation_space.shape[0]

        print(
            f"\nEnvironnement créé avec succès : "
            f"n_actions={n_actions}, num_inputs={num_inputs}, "
            f"obs_shape={temp_env.observation_space.shape}"
        )
        return n_actions, num_inputs

    except Exception as e:
        raise RuntimeError(f"Impossible de créer l'environnement pour lire ses dimensions : {e}")

    finally:
        if temp_env is not None:
            temp_env.close()


# =========================================================
# 3) Construction du modèle
# =========================================================

def build_model(config, num_inputs, n_actions, device):
    model_type = config.get("model_type", "lstm").lower()
    use_score_model = config.get("use_score_model", False)

    action_space = gym.spaces.Discrete(n_actions)

    if model_type == "lstm":
        if use_score_model:
            raise ValueError("use_score_model=True n'est prévu ici que pour le Transformer.")

        model = A3CSharedLSTM(
            num_inputs=num_inputs,
            action_space=action_space,
            lstm_hidden_size=config.get("lstm_hidden_size", 512)
        )

    elif model_type == "transformer":
        transformer_cls = (
            A3CSharedTransformerScore
            if use_score_model
            else A3CSharedTransformer
        )

        model = transformer_cls(
            num_inputs=num_inputs,
            action_space=action_space,
            d_model=config.get("d_model", 512),
            nhead=config.get("nhead", 8),
            num_layers=config.get("num_layers", 2),
            dim_feedforward=config.get("dim_feedforward", 1024),
            max_context=config.get("max_context", 32),
            dropout=config.get("dropout", 0.1),
        )

    else:
        raise ValueError(
            f"model_type inconnu : {model_type}. Utilise 'lstm' ou 'transformer'."
        )

    model = model.to(device)

    print(
        f"Modèle '{model_type}' "
        f"{'(score)' if use_score_model else ''} "
        f"initialisé sur {device}."
    )

    return model

# =========================================================
# 4) Chargement du dernier checkpoint si disponible
# =========================================================

import os
import glob
import torch


def load_latest_checkpoint(model, optimizer=None, checkpoint_folder="checkpoints", device="cpu"):
    start_frame_count = 0

    checkpoint_files = glob.glob(
        os.path.join(checkpoint_folder, "shared_model_checkpoint_frame_*.pth")
    )

    if not checkpoint_files:
        print("\nAucun checkpoint trouvé. Démarrage depuis 0.")
        if optimizer is None:
            return model, start_frame_count
        return model, optimizer, start_frame_count

    checkpoint_files.sort(
        key=lambda x: int(os.path.basename(x).split("_")[-1].split(".")[0])
    )
    latest_checkpoint_path = checkpoint_files[-1]

    try:
        print(f"\nChargement du checkpoint : {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)

        # Nouveau format : dict complet
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])

            if optimizer is not None and "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                print("État de l'optimizer chargé avec succès.")
            elif optimizer is not None:
                print("Attention : checkpoint sans optimizer_state_dict. Optimizer réinitialisé.")

            start_frame_count = checkpoint.get(
                "frame_count",
                int(os.path.basename(latest_checkpoint_path).split("_")[-1].split(".")[0])
            )

        # Ancien format : state_dict brut du modèle
        else:
            model.load_state_dict(checkpoint)

            start_frame_count = int(
                os.path.basename(latest_checkpoint_path).split("_")[-1].split(".")[0]
            )

            if optimizer is not None:
                print("Ancien checkpoint détecté : pas d'état optimizer à charger.")

        print(f"Checkpoint chargé avec succès. Reprise à frame {start_frame_count}.")

        if optimizer is None:
            return model, start_frame_count
        return model, optimizer, start_frame_count

    except RuntimeError as e:
        print(f"\nErreur de chargement du checkpoint : {e}")
        print("On repart d'un modèle fraîchement initialisé à frame 0.")

        if optimizer is None:
            return model, 0
        return model, optimizer, 0

    except Exception as e:
        print(f"\nErreur inattendue lors du chargement du checkpoint : {e}")
        print("On repart d'un modèle fraîchement initialisé à frame 0.")

        if optimizer is None:
            return model, 0
        return model, optimizer, 0

# =========================================================
# 5) Construction de l'optimiseur
# =========================================================

def build_optimizer(config, model):
    optimizer_name = config.get("optimizer", "adam").lower()

    if optimizer_name == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.get("lr", 1e-4),
            eps=config.get("eps", 1e-8),
            amsgrad=config.get("amsgrad", False)
        )

    elif optimizer_name == "rmsprop":
        optimizer = optim.RMSprop(
            model.parameters(),
            lr=config.get("lr", 1e-4),
            alpha=config.get("alpha", 0.99),
            eps=config.get("eps", 1e-8),
            momentum=config.get("momentum", 0.0),
            centered=config.get("centered", False)
        )

    else:
        raise ValueError(f"Optimiseur inconnu : {optimizer_name}")

    print(f"Optimiseur '{optimizer_name}' initialisé.")
    return optimizer

# =========================================================
# 6) Récupération de la bonne fonction d'évaluation
# =========================================================


def get_evaluate_fn(config):
    model_type = config.get("model_type", "lstm").lower()

    if model_type == "lstm":
        return lambda shared_model, env, num_eval_episodes: evaluate_policy_LSTM(
            shared_model,
            env,
            num_eval_episodes=num_eval_episodes,
            lstm_hidden_size=config.get("lstm_hidden_size", 512)
        )

    elif model_type == "transformer":
        return lambda shared_model, env, num_eval_episodes: evaluate_policy_TRANS(
            shared_model,
            env,
            num_eval_episodes=num_eval_episodes,
            config=config
        )

    else:
        raise ValueError(f"model_type inconnu : {model_type}")

# =========================================================
# 7) Lancement principal de l'entraînement
# =========================================================

def run_training(config):
    device = torch.device(
        config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"\nDevice utilisé : {device}")

    n_actions, num_inputs = get_env_specs(config)

    shared_model = build_model(config, num_inputs, n_actions, device)
    optimizer = build_optimizer(config, shared_model)

    resume = config.get("resume", True)
    start_frame_count = 0

    if resume:
        shared_model, optimizer, start_frame_count = load_latest_checkpoint(
            shared_model,
            optimizer,
            checkpoint_folder=config.get("checkpoint_folder", "checkpoints"),
            device=device
        )

    print(
        f"\nDébut entraînement à partir de frame {start_frame_count} "
        f"jusqu'à {config.get('max_frames', config.get('min_frames')):,} frames."
    )

    use_full_train = config.get("use_full_train", True)
    use_score_model = config.get("use_score_model", False)

    if use_score_model and not use_full_train:
        raise ValueError(
            "use_score_model=True nécessite use_full_train=True, "
            "car train_function_mini n'est pas adaptée au score."
        )

    if use_full_train:
        evaluate_fn = get_evaluate_fn(config)

        if use_score_model:
            result = train_function_score(
                config=config,
                shared_model=shared_model,
                optimizer=optimizer,
                evaluate_policy_fn=evaluate_fn,
                start_frame=start_frame_count
            )
        else:
            result = train_function(
                config=config,
                shared_model=shared_model,
                optimizer=optimizer,
                evaluate_policy_fn=evaluate_fn,
                start_frame=start_frame_count
            )
    else:
        result = train_function_mini(
            config=config,
            shared_model=shared_model,
            optimizer=optimizer,
            start_frame=start_frame_count
        )

    print("\nEntraînement terminé.")
    return shared_model, optimizer, result