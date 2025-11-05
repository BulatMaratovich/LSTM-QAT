"""Model definitions for sentiment classification."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class FourGateLSTMCell(nn.Module):
    """LSTM cell with explicit per-gate linear layers for quantization hooks."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        gates = ("input", "forget", "cell", "output")
        self.input_linears = nn.ModuleDict(
            {gate: nn.Linear(input_dim, hidden_dim) for gate in gates}
        )
        self.hidden_linears = nn.ModuleDict(
            {gate: nn.Linear(hidden_dim, hidden_dim, bias=False) for gate in gates}
        )

    def forward(self, x: Tensor, state: Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
        h_prev, c_prev = state
        i = torch.sigmoid(
            self.input_linears["input"](x) + self.hidden_linears["input"](h_prev)
        )
        f = torch.sigmoid(
            self.input_linears["forget"](x) + self.hidden_linears["forget"](h_prev)
        )
        g = torch.tanh(
            self.input_linears["cell"](x) + self.hidden_linears["cell"](h_prev)
        )
        o = torch.sigmoid(
            self.input_linears["output"](x) + self.hidden_linears["output"](h_prev)
        )
        c = f * c_prev + i * g
        h = o * torch.tanh(c)
        return h, c

    @property
    def quantizable_modules(self) -> List[nn.Module]:
        """Return linear layers suitable for quantization."""
        return list(self.input_linears.values()) + list(self.hidden_linears.values())


class CellStack(nn.Module):
    """Stacked LSTM cells assembled from :class:`FourGateLSTMCell` blocks."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.cells = nn.ModuleList()
        for layer in range(num_layers):
            in_dim = input_dim if layer == 0 else hidden_dim
            self.cells.append(FourGateLSTMCell(in_dim, hidden_dim))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, embeddings: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        batch_size, max_steps, _ = embeddings.shape
        device = embeddings.device
        hidden_states: List[Tensor] = []
        output = embeddings

        steps = torch.arange(max_steps, device=device).unsqueeze(0)
        masks = steps < lengths.unsqueeze(1)

        for idx, cell in enumerate(self.cells):
            h_t = embeddings.new_zeros(batch_size, cell.hidden_dim)
            c_t = embeddings.new_zeros(batch_size, cell.hidden_dim)
            outputs: List[Tensor] = []
            for step in range(max_steps):
                mask_t = masks[:, step].float().unsqueeze(-1)
                h_candidate, c_candidate = cell(output[:, step, :], (h_t, c_t))
                h_t = mask_t * h_candidate + (1.0 - mask_t) * h_t
                c_t = mask_t * c_candidate + (1.0 - mask_t) * c_t
                outputs.append(h_t.unsqueeze(1))
            output = torch.cat(outputs, dim=1)
            if idx < len(self.cells) - 1:
                output = self.dropout(output)
            hidden_states.append(h_t.unsqueeze(0))

        final_hidden = torch.cat(hidden_states, dim=0)
        return output, final_hidden

    def quantizable_modules(self) -> List[nn.Module]:
        modules: List[nn.Module] = []
        for cell in self.cells:
            modules.extend(cell.quantizable_modules)
        return modules


class SentimentLSTM(nn.Module):
    """LSTM-based sentiment classifier with optional gate-level control.

    Parameters
    ----------
    vocab_size: int
        Size of the token vocabulary.
    embed_dim: int
        Dimensionality of the token embeddings.
    hidden_dim: int
        Hidden size for the LSTM layers.
    num_layers: int
        Number of stacked LSTM layers.
    dropout: float
        Dropout applied after embeddings and between stacked layers.
    bidirectional: bool, optional
        Enable bidirectional LSTM. Only supported for the fused LSTM variant.
    cell_based: bool, optional
        Construct the recurrent core from explicit gate linears, which is useful
        when experimenting with custom fake-quant modules.
    classifier_dropout: float, optional
        Additional dropout right before the classification head.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        bidirectional: bool = False,
        cell_based: bool = False,
        classifier_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if cell_based and bidirectional:
            raise ValueError("cell_based=True is currently supported for unidirectional LSTMs only.")

        self.cell_based = cell_based
        self.bidirectional = bidirectional
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if cell_based:
            self.recurrent = CellStack(embed_dim, hidden_dim, num_layers, dropout=dropout)
            lstm_output_dim = hidden_dim
        else:
            self.recurrent = nn.LSTM(
                input_size=embed_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=bidirectional,
                batch_first=True,
            )
            lstm_output_dim = hidden_dim * (2 if bidirectional else 1)

        self.classifier_dropout = nn.Dropout(classifier_dropout) if classifier_dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(lstm_output_dim, 1)
        self.activation = nn.Sigmoid()

    def forward(
        self,
        input_ids: Tensor,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        """Run the model forward and return probabilities in ``[0, 1]``."""
        if lengths is None:
            lengths = (input_ids != 0).sum(dim=1)
        embeddings = self.embedding_dropout(self.embedding(input_ids))

        if self.cell_based:
            outputs, hidden = self.recurrent(embeddings, lengths)
            final_hidden = hidden[-1]
        else:
            packed = pack_padded_sequence(
                embeddings,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            packed_outputs, (hidden, _) = self.recurrent(packed)
            outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True)
            final_hidden = (
                torch.cat((hidden[-2], hidden[-1]), dim=1)
                if self.bidirectional
                else hidden[-1]
            )

        logits = self.classifier(self.classifier_dropout(final_hidden))
        probabilities = self.activation(logits).squeeze(-1)
        return probabilities

    def quantizable_modules(self) -> List[nn.Module]:
        """Expose quantizable layers to quantization strategies."""
        modules: List[nn.Module] = []
        if hasattr(self.recurrent, "quantizable_modules"):
            modules.extend(self.recurrent.quantizable_modules())
        modules.append(self.classifier)
        return modules
