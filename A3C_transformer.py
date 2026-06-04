#modele A3C pour Pacman avec transformer
# Add weight initialization to the A3CSharedLSTM class definition

#modele A3C pour Pacman avec transformer
# Add weight initialization to the A3CSharedTransformer class definition

import torch
import torch.nn as nn


class A3CSharedTransformer(nn.Module):
    """
    num_inputs : nombre de canaux en entrée (4 si tu empiles 4 frames Atari)
    action_space : espace d’actions Gymnasium / nombre d’actions possibles.
    d_model=512 : taille du vecteur interne du Transformer.
    nhead=8 : nombre de têtes d’attention.
    num_layers=2 : nombre de blocs Transformer empilés.
    dim_feedforward=1024 : taille du MLP interne dans chaque bloc Transformer.
    max_context=32 : nombre maximum de pas de temps mémorisés / taille de la mémoire temporelle glissante
            représente combien de frames récentes le modèle peut relire pour reconstruire la dynamique du jeu.
    dropout=0.1 : régularisation.
    """
    def __init__(
        self,
        num_inputs,
        action_space,
        d_model=512,
        nhead=8,
        num_layers=2,
        dim_feedforward=1024,
        max_context=32,
        dropout=0.1,
    ):
        super(A3CSharedTransformer, self).__init__()

        self.d_model = d_model
        self.max_context = max_context

        # Shared convolutional encoder
        self.conv = nn.Sequential(
            nn.Conv2d(num_inputs, 32, kernel_size=8, stride=4), #input (B, C, 84, 84) B = batch, C = nombre de canaux, souvent -> (B, 32,20,20)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), #(B,32,20) -> (B,64,9,9)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), #(B,64,9,9) -> (B,3136)
            nn.ReLU()
        )

        # Compute flattened conv size
        self._get_conv_output_size((num_inputs, 84, 84))

        # Projection from conv features to transformer embedding space
        self.input_proj = nn.Linear(self._conv_output_size, d_model)

        # LayerNorm pour stabiliser l'entrée du Transformer
        self.input_norm = nn.LayerNorm(d_model)
        
        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_context, d_model))

        # Shared transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        # Actor / Critic heads
        num_outputs = action_space.n
        self.actor_linear = nn.Linear(d_model, num_outputs)
        self.critic_linear = nn.Linear(d_model, 1)

        self._initialize_weights()
        self.train()

    def _get_conv_output_size(self, shape):
        """
        utilitaire pour calculer automatique taille du vecteur de sortie produit par les conv
        """
        with torch.no_grad():
            o = self.conv(torch.zeros(1, *shape))
        self._conv_output_size = o.view(1, -1).size(1)

    def _initialize_weights(self):
        # Conv layers
        for layer in self.conv:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

        # Input projection
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.constant_(self.input_proj.bias, 0)

        # Input norm
        nn.init.ones_(self.input_norm.weight)
        nn.init.zeros_(self.input_norm.bias)

        # Positional embeddings
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

        # Transformer
        for name, param in self.transformer.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                if "norm" in name and "weight" in name:
                    nn.init.ones_(param)
                else:
                    nn.init.zeros_(param)

        # Actor head
        nn.init.xavier_uniform_(self.actor_linear.weight, gain=0.01)
        nn.init.constant_(self.actor_linear.bias, 0)

        # Critic head
        nn.init.xavier_uniform_(self.critic_linear.weight)
        nn.init.constant_(self.critic_linear.bias, 0)

    def init_memory(self, batch_size, device):
        hx = torch.zeros(batch_size, 0, self.d_model, device=device)
        cx = None
        return hx, cx

    def _generate_causal_mask(self, seq_len, device):
        # Prevent token t from attending to future tokens
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1
        )

    def forward(self, inputs, hx=None, cx=None):
        """
        inputs: (batch_size, num_channels, 84, 84)
        hx:     transformer memory buffer, shape (batch_size, seq_len, d_model)
                or None at episode start
        cx:     unused, kept only for compatibility with old A3C API
        """

        batch_size = inputs.size(0)

        # Shared conv encoder
        conv_out = self.conv(inputs)
        conv_out = conv_out.view(batch_size, -1)
        
        # Current token
        token = self.input_proj(conv_out)   # (B, d_model)
        token = self.input_norm(token)      # (B, d_model)
        token = token.unsqueeze(1)          # (B, 1, d_model)

        # Current token
        token = self.input_proj(conv_out).unsqueeze(1)  # (B, 1, d_model)

        # Init memory if needed
        if hx is None:
            hx,cx = self.init_memory(batch_size, inputs.device)

        if hx.dim() != 3:
            raise ValueError(
                f"hx must have shape (batch_size, seq_len, d_model), got {hx.shape}"
            )

        # Append current token to context and keep only the last max_context tokens
        memory = torch.cat([hx, token], dim=1)
        memory = memory[:, -self.max_context:, :]  # (B, T, d_model)

        seq_len = memory.size(1)

        # Add positional embeddings
        x = memory + self.pos_embedding[:, :seq_len, :]

        # Causal attention mask
        causal_mask = self._generate_causal_mask(seq_len, inputs.device)

        # Transformer
        x = self.transformer(x, mask=causal_mask)

        # Use the last token representation as shared feature
        shared_features = x[:, -1, :]  # (B, d_model)

        # Actor / Critic
        policy_logits = self.actor_linear(shared_features)
        value = self.critic_linear(shared_features)

        # We return updated memory as hx, cx is no longer used
        new_hx = memory.detach()
        new_cx = None

        return value, policy_logits, new_hx, new_cx

class A3CSharedTransformerScore(nn.Module):
    """
    num_inputs : nombre de canaux en entrée (4 si tu empiles 4 frames Atari)
    action_space : espace d’actions Gymnasium / nombre d’actions possibles.
    d_model=512 : taille du vecteur interne du Transformer.
    nhead=8 : nombre de têtes d’attention.
    num_layers=2 : nombre de blocs Transformer empilés.
    dim_feedforward=1024 : taille du MLP interne dans chaque bloc Transformer.
    max_context=32 : nombre maximum de pas de temps mémorisés / taille de la mémoire temporelle glissante
            représente combien de frames récentes le modèle peut relire pour reconstruire la dynamique du jeu.
    dropout=0.1 : régularisation.
    """
    def __init__(
        self,
        num_inputs,
        action_space,
        d_model=512,
        nhead=8,
        num_layers=2,
        dim_feedforward=1024,
        max_context=32,
        dropout=0.1,
    ):
        super(A3CSharedTransformerScore, self).__init__()

        self.d_model = d_model
        self.max_context = max_context

        # Shared convolutional encoder
        self.conv = nn.Sequential(
            nn.Conv2d(num_inputs, 32, kernel_size=8, stride=4), #input (B, C, 84, 84) B = batch, C = nombre de canaux, souvent -> (B, 32,20,20)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), #(B,32,20) -> (B,64,9,9)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), #(B,64,9,9) -> (B,3136)
            nn.ReLU()
        )

        # Compute flattened conv size
        self._get_conv_output_size((num_inputs, 84, 84))

        # Projection from conv features to transformer embedding space
        self.input_proj = nn.Linear(self._conv_output_size, d_model)

        # LayerNorm pour stabiliser l'entrée du Transformer
        self.input_norm = nn.LayerNorm(d_model)

        # Embedding du score normalisé
        self.score_embed = nn.Linear(1, d_model)
        self.score_norm = nn.LayerNorm(d_model)
        
        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_context, d_model))

        # Shared transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        # Actor / Critic heads
        num_outputs = action_space.n
        self.actor_linear = nn.Linear(d_model, num_outputs)
        self.critic_linear = nn.Linear(d_model, 1)

        self._initialize_weights()
        self.train()

    def _get_conv_output_size(self, shape):
        """
        utilitaire pour calculer automatique taille du vecteur de sortie produit par les conv
        """
        with torch.no_grad():
            o = self.conv(torch.zeros(1, *shape))
        self._conv_output_size = o.view(1, -1).size(1)

    def _initialize_weights(self):
        # Conv layers
        for layer in self.conv:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

        # Input projection
        nn.init.xavier_uniform_(self.input_proj.weight)
        nn.init.constant_(self.input_proj.bias, 0)

        # Input norm
        nn.init.ones_(self.input_norm.weight)
        nn.init.zeros_(self.input_norm.bias)

        # Score embedding
        nn.init.xavier_uniform_(self.score_embed.weight)
        nn.init.constant_(self.score_embed.bias, 0)
        
        nn.init.ones_(self.score_norm.weight)
        nn.init.zeros_(self.score_norm.bias)

        # Positional embeddings
        nn.init.normal_(self.pos_embedding, mean=0.0, std=0.02)

        # Transformer
        for name, param in self.transformer.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                if "norm" in name and "weight" in name:
                    nn.init.ones_(param)
                else:
                    nn.init.zeros_(param)

        # Actor head
        nn.init.xavier_uniform_(self.actor_linear.weight, gain=0.01)
        nn.init.constant_(self.actor_linear.bias, 0)

        # Critic head
        nn.init.xavier_uniform_(self.critic_linear.weight)
        nn.init.constant_(self.critic_linear.bias, 0)

    def init_memory(self, batch_size, device):
        hx = torch.zeros(batch_size, 0, self.d_model, device=device)
        cx = None
        return hx, cx

    def _generate_causal_mask(self, seq_len, device):
        # Prevent token t from attending to future tokens
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1
        )

    def forward(self, inputs, hx=None, cx=None,score=None):
        """
        inputs: (batch_size, num_channels, 84, 84)
        hx:     transformer memory buffer, shape (batch_size, seq_len, d_model)
                or None at episode start
        cx:     unused, kept only for compatibility with old A3C API
        """

        batch_size = inputs.size(0)

        # Shared conv encoder
        conv_out = self.conv(inputs)
        conv_out = conv_out.view(batch_size, -1)
        
        # Current token
        token = self.input_proj(conv_out)   # (B, d_model)
        token = self.input_norm(token)      # (B, d_model)

        # Score contextuel
        if score is not None:
            score = score.view(batch_size, 1).to(inputs.device).float()
            score_emb = self.score_embed(score)
            score_emb = self.score_norm(score_emb)
            token = token + score_emb
        
        token = token.unsqueeze(1)          # (B, 1, d_model)

        # Current token
        # token = self.input_proj(conv_out).unsqueeze(1)  # (B, 1, d_model)

        # Init memory if needed
        if hx is None:
            hx,cx = self.init_memory(batch_size, inputs.device)

        if hx.dim() != 3:
            raise ValueError(
                f"hx must have shape (batch_size, seq_len, d_model), got {hx.shape}"
            )

        # Append current token to context and keep only the last max_context tokens
        memory = torch.cat([hx, token], dim=1)
        memory = memory[:, -self.max_context:, :]  # (B, T, d_model)

        seq_len = memory.size(1)

        # Add positional embeddings
        x = memory + self.pos_embedding[:, :seq_len, :]

        # Causal attention mask
        causal_mask = self._generate_causal_mask(seq_len, inputs.device)

        # Transformer
        x = self.transformer(x, mask=causal_mask)

        # Use the last token representation as shared feature
        shared_features = x[:, -1, :]  # (B, d_model)

        # Actor / Critic
        policy_logits = self.actor_linear(shared_features)
        value = self.critic_linear(shared_features)

        # We return updated memory as hx, cx is no longer used
        new_hx = memory.detach()
        new_cx = None

        return value, policy_logits, new_hx, new_cx


class A3CSharedLSTM(nn.Module):
    def __init__(self, num_inputs, action_space, lstm_hidden_size=512):
        super(A3CSharedLSTM, self).__init__()
        self.lstm_hidden_size = lstm_hidden_size

        self.conv = nn.Sequential(
            nn.Conv2d(num_inputs, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )

        self._get_conv_output_size((num_inputs, 84, 84))
        self.lstm_input_size = self._conv_output_size
        self.lstm = nn.LSTMCell(self.lstm_input_size, self.lstm_hidden_size)

        num_outputs = action_space.n
        self.actor_linear = nn.Linear(self.lstm_hidden_size, num_outputs)
        self.critic_linear = nn.Linear(self.lstm_hidden_size, 1)

        for layer in self.conv:
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias_ih' in name:
                nn.init.constant_(param, 0)
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1)
            elif 'bias_hh' in name:
                nn.init.constant_(param, 0)

        nn.init.xavier_uniform_(self.actor_linear.weight, gain=0.01)
        nn.init.constant_(self.actor_linear.bias, 0)

        nn.init.xavier_uniform_(self.critic_linear.weight)
        nn.init.constant_(self.critic_linear.bias, 0)

    def _get_conv_output_size(self, shape):
        with torch.no_grad():
            o = self.conv(torch.zeros(1, *shape))
        self._conv_output_size = o.view(1, -1).size(1)

    def init_memory(self, batch_size, device):
        hx = torch.zeros(batch_size, self.lstm_hidden_size, device=device)
        cx = torch.zeros(batch_size, self.lstm_hidden_size, device=device)
        return hx, cx

    def forward(self, inputs, hx, cx):
        conv_out = self.conv(inputs)
        conv_out_flattened = conv_out.view(conv_out.size(0), -1)

        hx, cx = self.lstm(conv_out_flattened, (hx, cx))

        shared_features = hx
        policy_logits = self.actor_linear(shared_features)
        value = self.critic_linear(shared_features)

        return value, policy_logits, hx, cx