import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

class PACDataset(Dataset):
    def __init__(self, features):
        self.features = torch.tensor(features, dtype=torch.float32)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], idx  


class PACWeightPredictor(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=128):
        super().__init__()

        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 64),
            nn.ReLU()
        )

        self.importance_net = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 6),
            nn.Sigmoid()
        )

        self.weight_predictor = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        encoded = self.feature_encoder(x)                  # [B, 64]
        importance_weights = self.importance_net(encoded)  # [B, 6]
        gate = importance_weights.mean(dim=1, keepdim=True)
        weighted_encoded = encoded * gate
        raw_weights = self.weight_predictor(weighted_encoded)  # [B, 3]
        final_weights = torch.softmax(raw_weights, dim=1)
        return final_weights, importance_weights


def complete_multi_view_loss(
    model,
    batch_features,
    batch_indices,
    df,
    patterns,
    beta=0.3,
    alpha=0.1,
    gamma=0.6,
    pattern_temp=1.0,
):

    weights, importance_weights = model(batch_features)
    device = batch_features.device
    batch_size = len(batch_indices)

    ranking_loss = torch.tensor(0.0, device=device)

    for i, idx_tensor in enumerate(batch_indices):
        idx = idx_tensor.item()
        if idx >= len(df):
            continue

        row = df.iloc[idx]
        ratios = torch.tensor(
            [
                row["Investment_Ratio"],
                row["Ideology_Ratio"],
                row["Competitiveness_Ratio"],
            ],
            dtype=torch.float32,
            device=device,
        )

        r_min = torch.min(ratios)
        r_max = torch.max(ratios)
        ratios_norm = (ratios - r_min) / (r_max - r_min + 1e-6)

        feature_magnitude = ratios_norm * 10.0 + 0.1
        target_probs = feature_magnitude / feature_magnitude.sum()

        kl = nn.KLDivLoss(reduction="batchmean")(
            torch.log(weights[i] + 1e-8),
            target_probs,
        )
        ranking_loss = ranking_loss + kl

        margin = 0.15
        for j in range(3):
            for k in range(j + 1, 3):
                if ratios_norm[j] > ratios_norm[k] + margin:
                    if weights[i][j] < weights[i][k]:
                        ranking_loss = ranking_loss + (weights[i][k] - weights[i][j]) * 2.0

    if batch_size > 0:
        ranking_loss = ranking_loss / batch_size

    log3 = np.log(3)
    entropy = -torch.sum(weights * torch.log(weights + 1e-8), dim=1)
    diversity_loss = torch.mean(entropy) / log3

    patterns_t = torch.tensor(patterns, dtype=torch.float32, device=device)  # [3,6]
    pattern_scores = torch.matmul(importance_weights, patterns_t.t())        # [B,3]
    ideal_view_weights = torch.softmax(pattern_scores * pattern_temp, dim=1)
    relevance_loss = nn.MSELoss()(weights, ideal_view_weights)

    total_loss = beta * ranking_loss + alpha * diversity_loss + gamma * relevance_loss
    return total_loss


def train_from_csv(
    csv_file_path,
    rule_matrix,
    epochs=500,
    batch_size=16,
    learning_rate=3e-4,
    device=None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(csv_file_path)
    feature_columns = [
        "Investment_Ratio",
        "Ideology_Ratio",
        "Competitiveness_Ratio",
        "Avg_Amount_Normalized_Ratio",
        "Total_Count_Normalized_Ratio",
        "Incumbent_Ratio",
    ]
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        return None, None, None

    features = df[feature_columns].values
    dataset = PACDataset(features)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = PACWeightPredictor(input_dim=6, hidden_dim=128).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    patterns = [
        rule_matrix["Investment"],
        rule_matrix["Ideology"],
        rule_matrix["Competitiveness"],
    ]

    train_losses = []

    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        cnt = 0
        for batch_features, batch_indices in dataloader:
            batch_features = batch_features.to(device)

            loss = complete_multi_view_loss(
                model,
                batch_features,
                batch_indices,
                df,
                patterns=patterns,
                beta=0.3,
                alpha=0.1,
                gamma=0.6,
                pattern_temp=1.0,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            cnt += 1

        if cnt > 0:
            avg_loss = epoch_loss / cnt
            train_losses.append(avg_loss)
            if epoch % 50 == 0:
                print(f"[TRAIN] Epoch {epoch:3d}, Loss={avg_loss:.4f}")

    return model, df, train_losses


def predict_weights_to_df(model, df, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    feature_columns = [
        "Investment_Ratio",
        "Ideology_Ratio",
        "Competitiveness_Ratio",
        "Avg_Amount_Normalized_Ratio",
        "Total_Count_Normalized_Ratio",
        "Incumbent_Ratio",
    ]
    features = df[feature_columns].values
    features_tensor = torch.tensor(features, dtype=torch.float32).to(device)

    model.eval()
    with torch.no_grad():
        weights_t, importance_weights_t = model(features_tensor)
        weights = weights_t.cpu().numpy()
        importance_weights = importance_weights_t.cpu().numpy()

    eps = 1e-3
    weights = np.maximum(weights, eps)
    weights = weights / weights.sum(axis=1, keepdims=True)

    out_df = df.copy()
    out_df["Investment_Weight"] = np.round(weights[:, 0], 3)
    out_df["Ideology_Weight"] = np.round(weights[:, 1], 3)
    out_df["Competitiveness_Weight"] = np.round(weights[:, 2], 3)

    feature_columns = [
        "Investment_Ratio",
        "Ideology_Ratio",
        "Competitiveness_Ratio",
        "Avg_Amount_Normalized_Ratio",
        "Total_Count_Normalized_Ratio",
        "Incumbent_Ratio",
    ]
    for i, col in enumerate(feature_columns):
        out_df[f"{col}_Importance"] = np.round(importance_weights[:, i], 3)

    return out_df