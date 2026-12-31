"""Fit a sequential posterior after MAP training, without updating the anchor."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from bayesadapt.datasets.curriculum import slice_indices
from bayesadapt.seq_lora.curvature import only_lora_a, slice_stats
from bayesadapt.seq_lora.posterior import fit_modules
from bayesadapt.seq_lora.predictive import draw_deltas, sample_logits, select_tau
from bayesadapt.utils import average_log_probs, move_to_device
from .laplace_trainer import WrappedModel
from .trainer import Trainer


class SeqLoraTrainer(Trainer):
    @property
    def wrapper_name(self):
        return "seq_lora"

    def load_lora(self):
        super().load_lora()
        if not self.cfg.lora.checkpoint and not self.cfg.lora.load_mle_checkpoint:
            raise ValueError("Set lora.checkpoint to a trained MAP adapter or BAG state_dict.pt")
        self._model.config.use_cache = False
        self.predictor = WrappedModel(self._model, autocast=self.device.type == "cuda").eval()
        self.deltas = None

    def _batch_order(self, dataset, indices):
        if not hasattr(dataset, "batch_order"):
            return indices
        return dataset.batch_order(indices, self.processor, self.cfg.collate_fn.get("max_length"))

    def test_sampling(self, dataset):
        return {"sampler": self._batch_order(dataset, range(len(dataset)))}

    def _loader(self, indices, size):
        dataset = self.trainloader.dataset
        order = self._batch_order(dataset, indices)
        return DataLoader(Subset(dataset, order), batch_size=size, collate_fn=self.trainloader.collate_fn)

    def _draw(self):
        self.deltas = draw_deltas(self.posterior, self.cfg.samples.test.backbone,
                                  self.cfg.seed, self.device)

    def predictive_log_probs(self, logits):
        logp = average_log_probs(logits)
        return (logp / self.cfg.optim.temperature).log_softmax(-1)

    @torch.no_grad()
    def _fit_tau(self, order):
        indices = np.random.default_rng(self.cfg.seed).permutation(order)[:self.cfg.optim.anchor_size].tolist()
        loader = self._loader(indices, self.cfg.optim.anchor_batch_size)
        batches = [move_to_device(batch, self.device)[0] for batch in loader]
        targets = [self.predictor(**x).double().log_softmax(-1) for x in batches]

        def measure(tau):
            divergences = []
            for x, ref in zip(batches, targets):
                scores = sample_logits(self.predictor, x, self.deltas, tau)
                logp = self.predictive_log_probs(scores.double())
                divergences.append((ref.exp() * (ref - logp)).sum(-1))
            kl = torch.cat(divergences).mean().item()
            print(f"Training anchor tau={tau:.5g} KL={kl:.6g}", flush=True)
            return kl

        return select_tau(measure, **self.cfg.optim.tau_search)

    def collect_slices(self, groups):
        self.model.eval()
        slices = []
        with only_lora_a(self.predictor) as layers:
            for i, indices in enumerate(groups):
                print(f"Fitting slice {i+1}/{len(groups)} ({len(indices)} examples)", flush=True)
                loader = self._loader(indices, self.cfg.optim.batch_size)
                stats = slice_stats(
                    self.predictor,
                    layers,
                    loader,
                    self.device,
                    seed=self.cfg.seed,
                    **self.cfg.optim.curvature
                )
                slices.append(stats)
        return slices

    def train(self, save=True, use_wandb=False):
        groups = slice_indices(self.trainloader.dataset, self.cfg.optim.n_slices, self.cfg.seed)
        self.fit_posterior(self.collect_slices(groups), sum(groups, []), save)

    def fit_posterior(self, slices, order, save=True):
        self.model.eval()
        self.posterior = fit_modules(slices, **self.cfg.optim.filter)
        self._draw()
        self.tau = self.cfg.optim.tau
        if self.tau is None:
            self.tau = self._fit_tau(order)
        print(f"Seq-LoRA tau={self.tau}", flush=True)
        if save:
            torch.save(dict(modules=self.posterior, tau=self.tau), Path(self.expdir) / "posterior.pt")
            self.save_model()

    def compute_logits(self, inputs):
        if self.deltas is None:
            anchor = torch.load(Path(self.expdir) / "state_dict.pt", map_location="cpu", weights_only=True)
            if any(not torch.equal(self.model.get_parameter(k).detach().cpu(), v)
                   for k, v in anchor.items()):
                raise ValueError("Saved Seq-LoRA posterior belongs to a different MAP adapter")
            saved = torch.load(Path(self.expdir) / "posterior.pt", map_location="cpu", weights_only=True)
            self.posterior = saved["modules"]
            self.tau = saved["tau"] if self.cfg.optim.tau is None else self.cfg.optim.tau
            self._draw()
        return sample_logits(self.predictor, inputs, self.deltas, self.tau)
