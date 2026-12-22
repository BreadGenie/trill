from contextlib import contextmanager
from typing import Dict, Iterator, List, Tuple

import torch
from torch import Tensor, nn

from .df3_core import GroupedLinearEinsum


def fake_quant_per_row_int8(w: Tensor, grouped_einsum: bool = False) -> Tensor:
    if w.ndim < 2 or w.numel() == 0:
        return w
    w_f = w.float()
    if grouped_einsum and w_f.ndim == 3:
        max_abs = w_f.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        scale = max_abs / 127.0
        q = torch.clamp(torch.round(w_f / scale), -127.0, 127.0) * scale
        return (w_f + (q - w_f).detach()).to(dtype=w.dtype)
    orig_shape = w_f.shape
    w_2d = w_f.reshape(orig_shape[0], -1)
    max_abs = w_2d.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w_2d / scale), -127.0, 127.0) * scale
    return (w_2d + (q - w_2d).detach()).reshape(orig_shape).to(dtype=w.dtype)


def _target_params(module: nn.Module) -> List[Tuple[str, nn.Parameter, bool]]:
    if isinstance(module, GroupedLinearEinsum):
        return [("weight", module.weight, True)]
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        return [("weight", module.weight, False)]
    if isinstance(module, nn.GRU):
        out: List[Tuple[str, nn.Parameter, bool]] = []
        for name, param in module.named_parameters(recurse=False):
            if (name.startswith("weight_ih") or name.startswith("weight_hh")) and param.ndim >= 2:
                out.append((name, param, False))
        return out
    return []


class QATController:
    def __init__(self, model: nn.Module):
        self.model = model
        self.enabled = False
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._backups: Dict[int, List[Tuple[nn.Parameter, Tensor]]] = {}

    def set_enabled(self, enabled: bool) -> None:
        if enabled == self.enabled:
            return
        if enabled:
            self._attach()
            self.enabled = True
        else:
            self._detach()
            self.enabled = False

    def _attach(self) -> None:
        self._detach()
        for mod in self.model.modules():
            targets = _target_params(mod)
            if not targets:
                continue
            mod_key = id(mod)

            def _pre_hook(_m: nn.Module, _inp, _targets=targets, _key=mod_key) -> None:
                saved: List[Tuple[nn.Parameter, Tensor]] = []
                with torch.no_grad():
                    for _, param, is_grouped in _targets:
                        saved.append((param, param.data.detach().clone()))
                        param.data.copy_(fake_quant_per_row_int8(param.data, grouped_einsum=is_grouped))
                self._backups[_key] = saved

            def _post_hook(_m: nn.Module, _inp, _out, _key=mod_key) -> None:
                saved = self._backups.pop(_key, None)
                if not saved:
                    return
                with torch.no_grad():
                    for param, orig in saved:
                        param.data.copy_(orig)

            self._handles.append(mod.register_forward_pre_hook(_pre_hook))
            self._handles.append(mod.register_forward_hook(_post_hook))

    def _detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        with torch.no_grad():
            for saved in self._backups.values():
                for param, orig in saved:
                    param.data.copy_(orig)
        self._backups.clear()


@contextmanager
def qat_context(model: nn.Module, enabled: bool = True) -> Iterator[nn.Module]:
    ctrl = getattr(model, "_qat_controller", None)
    if ctrl is None:
        ctrl = QATController(model)
        setattr(model, "_qat_controller", ctrl)
    prev = ctrl.enabled
    ctrl.set_enabled(enabled)
    try:
        yield model
    finally:
        ctrl.set_enabled(prev)


def set_qat(model: nn.Module, enabled: bool) -> None:
    ctrl = getattr(model, "_qat_controller", None)
    if ctrl is None:
        ctrl = QATController(model)
        setattr(model, "_qat_controller", ctrl)
    ctrl.set_enabled(enabled)


def quantize_model_weights_int8_inplace(model: nn.Module) -> Dict[str, Tensor]:
    backups: Dict[str, Tensor] = {}
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            for p_name, param, is_grouped in _target_params(mod):
                full_name = f"{mod_name}.{p_name}" if mod_name else p_name
                backups[full_name] = param.data.detach().clone()
                param.data.copy_(fake_quant_per_row_int8(param.data, grouped_einsum=is_grouped))
    return backups


def restore_model_weights(model: nn.Module, backups: Dict[str, Tensor]) -> None:
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, orig in backups.items():
            if name in params:
                params[name].data.copy_(orig)


def int8_weight_error_stats(model: nn.Module) -> Dict[str, float]:
    max_rel = 0.0
    total_sq = 0.0
    total_ref = 0.0
    count = 0
    with torch.no_grad():
        for mod in model.modules():
            for _, param, is_grouped in _target_params(mod):
                w = param.data.float()
                q = fake_quant_per_row_int8(w, grouped_einsum=is_grouped)
                diff = w - q
                sq = float(diff.square().sum().item())
                ref = float(w.square().sum().item())
                total_sq += sq
                total_ref += ref
                if ref > 0.0:
                    max_rel = max(max_rel, float((sq / ref) ** 0.5))
                count += 1
    snr_db = float("inf") if total_sq <= 1e-24 else 10.0 * torch.log10(torch.tensor(total_ref / total_sq)).item()
    return {
        "n_tensors": float(count),
        "weight_sqnr_db": float(snr_db),
        "max_rel_l2": float(max_rel),
    }


@contextmanager
def eval_simulated_int8(model: nn.Module) -> Iterator[nn.Module]:
    was_training = model.training
    ctrl = getattr(model, "_qat_controller", None)
    prev_qat = ctrl.enabled if ctrl is not None else False
    if ctrl is not None:
        ctrl.set_enabled(False)
    backups = quantize_model_weights_int8_inplace(model)
    model.eval()
    try:
        yield model
    finally:
        restore_model_weights(model, backups)
        if was_training:
            model.train()
        if ctrl is not None:
            ctrl.set_enabled(prev_qat)
