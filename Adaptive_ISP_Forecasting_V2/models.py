# Extracted from supplied run_real_experiments.py, lines 197–305
import torch
from torch import nn
class PatchTST(nn.Module):
    """
    PatchTST: A Time Series is Worth 64 Words (NeurIPS 2023)
    IMPROVED: Larger model, better regularization
    """

    def __init__(self, seq_len: int, pred_len: int, d_model: int = 128,
                 n_heads: int = 8, n_layers: int = 3, patch_size: int = 8,
                 n_features: int = 1, dropout: float = 0.2):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_size = patch_size
        self.n_patches = seq_len // patch_size

        # Patch embedding
        self.patch_embedding = nn.Linear(patch_size * n_features, d_model)

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, self.n_patches, d_model))

        # IMPROVED: Larger transformer with more layers and heads
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # IMPROVED: Layer normalization before prediction
        self.layer_norm = nn.LayerNorm(d_model)

        # Prediction head
        self.prediction_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, pred_len * n_features)
        )

    def forward(self, x):
        # x shape: (batch, seq_len, n_features)
        batch_size = x.size(0)
        n_features = x.size(2)

        # Patching
        x = x.unfold(1, self.patch_size, self.patch_size)  # (batch, n_patches, patch_size, n_features)
        x = x.reshape(batch_size, self.n_patches, -1)  # (batch, n_patches, patch_size * n_features)

        # Patch embedding
        x = self.patch_embedding(x) + self.pos_encoding

        # Transformer encoding
        x = self.transformer_encoder(x)

        # Layer normalization
        x = self.layer_norm(x)

        # Global pooling
        x = x.mean(dim=1)  # (batch, d_model)

        # Prediction
        output = self.prediction_head(x)  # (batch, pred_len * n_features)
        output = output.reshape(batch_size, self.pred_len, n_features)

        return output


class DLinear(nn.Module):
    """
    DLinear: Are Transformers Effective for Time Series Forecasting? (AAAI 2023)
    IMPROVED: Better trend-seasonal decomposition
    """

    def __init__(self, seq_len: int, pred_len: int, n_features: int = 1, dropout: float = 0.1):
        super().__init__()

        # IMPROVED: Use moving average for trend extraction
        self.avg_pool = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)

        # Trend component
        self.trend_linear = nn.Linear(seq_len, pred_len)

        # Seasonal component
        self.seasonal_linear = nn.Linear(seq_len, pred_len)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x shape: (batch, seq_len, n_features)
        batch_size, seq_len, n_features = x.shape

        # Improved trend extraction using average pooling
        x_pooled = self.avg_pool(x.permute(0, 2, 1)).permute(0, 2, 1)
        trend = x_pooled
        seasonal = x - x_pooled

        # Transpose for linear layers
        trend = trend.permute(0, 2, 1)  # (batch, n_features, seq_len)
        seasonal = seasonal.permute(0, 2, 1)  # (batch, n_features, seq_len)

        # Apply linear transformations
        trend_out = self.dropout(self.trend_linear(trend))  # (batch, n_features, pred_len)
        seasonal_out = self.dropout(self.seasonal_linear(seasonal))  # (batch, n_features, pred_len)

        # Combine
        output = (trend_out + seasonal_out).permute(0, 2, 1)  # (batch, pred_len, n_features)

        return output
