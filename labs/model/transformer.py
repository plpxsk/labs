"""Landmark visit encoder. Imported only inside a requested transformer job."""
from copy import deepcopy

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from torch import nn

from labs import config
from labs.model.features import CLINICAL, LABS, baseline_window
from labs.model.timing import timed
from labs.model.weights import weights

WINDOWS = {"transformer": lambda frame: frame, "transformer-baseline": baseline_window}


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visit = nn.Linear(2 * len(LABS), config.TRANSFORMER_WIDTH)
        self.clinical = nn.Linear(len(CLINICAL), config.TRANSFORMER_WIDTH)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            config.TRANSFORMER_WIDTH, config.TRANSFORMER_HEADS, dim_feedforward=config.TRANSFORMER_FEEDFORWARD, batch_first=True),
            config.TRANSFORMER_LAYERS, enable_nested_tensor=False)
        self.reconstruct = nn.Linear(config.TRANSFORMER_WIDTH, len(LABS))
        self.risk = nn.Linear(config.TRANSFORMER_WIDTH, 1)

    def forward(self, clinical, values, flags, days, padding):
        width = config.TRANSFORMER_WIDTH
        rate = torch.exp(torch.arange(0, width, 2, device=days.device) * (-np.log(10000) / width))
        angle = days.unsqueeze(-1) * rate
        time = torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)
        visits = self.visit(torch.cat((values, flags.float()), -1)) + time
        seq = torch.cat((self.clinical(clinical).unsqueeze(1), visits), 1)
        mask = nn.functional.pad(padding, (1, 0), value=False)
        encoded = self.blocks(seq, src_key_padding_mask=mask)
        return self.reconstruct(encoded[:, 1:]), self.risk(encoded[:, 0]).flatten()


class Forecaster:
    def __init__(self, train, histories):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = Encoder().to(self.device)
        self.clinical = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                      StandardScaler()).fit(train.select(CLINICAL).to_numpy())
        records = [s for s in histories["sequence"].to_list() if s]
        values = np.concatenate([np.asarray(s, dtype=float) for s in records])
        self.mean = np.nan_to_num(np.nanmean(values, axis=0))
        scale = np.nanstd(values, axis=0)
        self.scale = np.where(scale > 0, scale, 1)

    def batch(self, frame):
        sequences = frame["sequence"].to_list()
        length = max(1, max(map(len, sequences)))
        values = np.full((len(frame), length, len(LABS)), np.nan, dtype=np.float32)
        days = np.zeros((len(frame), length), dtype=np.float32)
        pad = np.ones_like(days, dtype=bool)
        for i, (seq, dates) in enumerate(zip(sequences, frame["days"].to_list())):
            if seq:
                values[i, :len(seq)] = (np.asarray(seq, dtype=float)-self.mean)/self.scale
                days[i, :len(seq)] = dates
                pad[i, :len(seq)] = False
        clinical = self.clinical.transform(frame.select(CLINICAL).to_numpy()).astype(np.float32)
        return [torch.as_tensor(x, device=self.device) for x in
                (clinical, np.nan_to_num(values), np.isfinite(values), days, pad)]

    @torch.no_grad()
    def predict(self, frame, hidden_lab=None):
        self.model.eval()
        predictions = []
        for chunk in frame.iter_slices(config.TRANSFORMER_BATCH):
            clinical, values, flags, days, padding = self.batch(chunk)
            if hidden_lab is not None:
                values[:, :, hidden_lab] = 0
                flags[:, :, hidden_lab] = False
            logits = self.model(clinical, values, flags, days, padding)[1]
            predictions.extend(logits.sigmoid().cpu().tolist())
        return np.asarray(predictions)


def train_stage(fitted, frame, weights, seed, epochs, after_epoch=None):
    """Pretrain on masked reconstruction when weights is None, otherwise fine-tune on weighted risk."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    rate = config.PRETRAIN_LEARNING_RATE if weights is None else config.FINE_TUNE_LEARNING_RATE
    optimizer = torch.optim.AdamW(fitted.model.parameters(), lr=rate)
    tensors = fitted.batch(frame)
    if weights is not None:
        labels = torch.tensor(frame["label"].to_numpy(), device=fitted.device, dtype=torch.float32)
        weights = torch.as_tensor(weights, device=fitted.device, dtype=torch.float32)
    for epoch in range(1, epochs+1):
        fitted.model.train()
        indices = rng.permutation(len(frame))
        for start in range(0, len(indices), config.TRANSFORMER_BATCH):
            batch = indices[start:start+config.TRANSFORMER_BATCH]
            clinical, x, flags, days, padding = [t[batch] for t in tensors]
            if weights is None:
                hidden = flags & ((torch.rand_like(x) < config.PRETRAIN_HIDDEN_VALUES)
                                  | (torch.rand_like(days) < config.PRETRAIN_HIDDEN_VISITS).unsqueeze(-1))
                if not hidden.any():
                    continue
                reconstructed, _ = fitted.model(clinical, x.masked_fill(hidden, 0), flags & ~hidden, days, padding)
                loss = nn.functional.mse_loss(reconstructed[hidden], x[hidden])
            else:
                _, logits = fitted.model(clinical, x, flags, days, padding)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, labels[batch], weight=weights[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if after_epoch:
            after_epoch(epoch)


def select_epochs(pretrained, train, window, seed, candidates=config.EPOCHS):
    """Choose fine-tuning epochs by IPCW log loss over inner folds split by patient.

    Each inner fold fine-tunes up to the largest candidate from the outer pretrained encoder,
    which never saw outcomes, and records the validation loss at each candidate epoch.
    """
    losses = np.zeros(len(candidates))
    splitter = StratifiedGroupKFold(config.INNER_FOLDS, shuffle=True, random_state=0)
    for a, b in splitter.split(np.arange(len(train)), train["label"].fill_null(-1), groups=train["patient_id"]):
        training, validation = train[a], train[b]
        w_fit, w_val = weights(training, training), weights(training, validation)
        rows, held = window(training.filter(w_fit > 0)), window(validation.filter(w_val > 0))
        model = deepcopy(pretrained)
        def record(epoch):
            if epoch in candidates:
                losses[candidates.index(epoch)] += log_loss(held["label"], model.predict(held), sample_weight=w_val[w_val > 0],
                                                        normalize=False, labels=[0, 1])
        train_stage(model, rows, w_fit[w_fit > 0], seed, max(candidates), record)
    return candidates[int(np.argmin(losses))]


def fit_variant(train, histories, seed, name, pretrain_epochs=config.PRETRAIN_EPOCHS, epoch_candidates=config.EPOCHS):
    """Pretrain an encoder, select fine-tuning epochs, then fine-tune one transformer variant.

    Each variant runs in its own container and pretrains its own copy of the encoder with the
    same seed and data, so the two variants differ only in the rows used after pretraining.
    """
    torch.manual_seed(seed)
    w = weights(train, train)
    known = train.filter(w > 0)
    window = WINDOWS[name]
    pretrained = Forecaster(known, histories)
    with timed(f"{name} seed {seed} pretraining"):
        train_stage(pretrained, histories, None, seed, pretrain_epochs)
    with timed(f"{name} seed {seed} epoch selection"):
        epochs = select_epochs(pretrained, train, window, seed, epoch_candidates)
    with timed(f"{name} seed {seed} fine-tuning ({epochs} epochs)"):
        fitted = deepcopy(pretrained)
        train_stage(fitted, window(known), w[w > 0], seed, epochs)
    return fitted, epochs
