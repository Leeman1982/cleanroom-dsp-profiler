"""
Reference renderer for NAM v0.7.0 "SlimmableContainer" / WaveNet files (black-box "truth" source).

This is *measurement tooling*: it lets us feed arbitrary test signals through a capture so a compact
DSP model can be identified from input/output pairs only. It never copies weights into the product.

Layout (verified by exact weight-count match for the 3-ch and 8-ch submodels):
  rechannel(C x 1, no bias)
  per layer:  conv[out][in][k] + bias | input_mixin(C x 1, no bias) | layer1x1(C x C) + bias
  head conv  [1][C][16] + bias   (causal, dilation 1, no activation)
  head_scale (1)
Layer: z = conv(h) + mixin(x) ; a = leaky_relu(z, 0.01) ; head += a ; h = h + 1x1(a)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class WaveNetSub:
    max_value: float
    channels: int
    kernel_sizes: list
    dilations: list
    head_k: int
    slope: float
    weights: np.ndarray
    head_scale_cfg: float
    meta: dict


def load_nam(path) -> tuple[dict, list[WaveNetSub]]:
    doc = json.loads(Path(path).read_text())
    meta = doc.get("metadata", {})
    subs = []
    if doc["architecture"] == "SlimmableContainer":
        entries = [(sm["max_value"], sm["model"]) for sm in doc["config"]["submodels"]]
    else:
        entries = [(1.0, doc)]
    for mv, m in entries:
        assert m["architecture"] == "WaveNet", m["architecture"]
        la = m["config"]["layers"]
        assert len(la) == 1, "single layer-array only"
        L = la[0]
        assert L["bottleneck"] == L["channels"], "bottleneck != channels not supported"
        assert not L["head1x1"]["active"] and L["layer1x1"]["active"]
        assert all(g == "none" for g in L["gating_mode"])
        acts = {(a["type"], a.get("negative_slope")) for a in L["activation"]}
        assert len(acts) == 1 and list(acts)[0][0] == "LeakyReLU", acts
        subs.append(
            WaveNetSub(
                max_value=float(mv),
                channels=int(L["channels"]),
                kernel_sizes=[int(k) for k in L["kernel_sizes"]],
                dilations=[int(d) for d in L["dilations"]],
                head_k=int(L["head"]["kernel_size"]),
                slope=float(list(acts)[0][1]),
                weights=np.asarray(m["weights"], dtype=np.float64),
                head_scale_cfg=float(m["config"]["head_scale"]),
                meta=m.get("metadata", {}),
            )
        )
    return meta, subs


def expected_weights(s: WaveNetSub) -> int:
    C = s.channels
    n = C
    for k in s.kernel_sizes:
        n += C * C * k + C + C + C * C + C
    n += C * s.head_k + 1 + 1
    return n


def _causal_conv(h: np.ndarray, w: np.ndarray, d: int) -> np.ndarray:
    """h:(Cin,N), w:(Cout,Cin,K) tap 0 = oldest; returns (Cout,N) with zero history."""
    Cout, Cin, K = w.shape
    N = h.shape[1]
    out = np.zeros((Cout, N))
    for k in range(K):
        sh = (K - 1 - k) * d
        if sh == 0:
            out += w[:, :, k] @ h
        elif sh < N:
            out[:, sh:] += w[:, :, k] @ h[:, : N - sh]
    return out


def render(x: np.ndarray, s: WaveNetSub, *, return_internals: bool = False, chunk: int = 1 << 17):
    """Render x through the net. Long inputs run in overlapping chunks (receptive-field context is
    discarded) - identical output, memory bounded by `chunk`."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) > 2 * chunk and not return_internals:
        rf = receptive_field(s)
        out = np.empty(len(x))
        for p in range(0, len(x), chunk):
            c0 = max(0, p - rf)
            y = _render(x[c0:p + chunk], s)
            out[p:p + chunk] = y[p - c0:]
        return out
    return _render(x, s, return_internals=return_internals)


def _render(x: np.ndarray, s: WaveNetSub, *, return_internals: bool = False):
    assert len(s.weights) == expected_weights(s), (len(s.weights), expected_weights(s))
    w = s.weights
    C = s.channels
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    p = 0
    rech = w[p : p + C].reshape(C, 1); p += C
    h = rech @ x[None, :]
    head = np.zeros((C, N))
    for k, d in zip(s.kernel_sizes, s.dilations):
        cw = w[p : p + C * C * k].reshape(C, C, k); p += C * C * k
        cb = w[p : p + C]; p += C
        mw = w[p : p + C].reshape(C, 1); p += C
        ow = w[p : p + C * C].reshape(C, C); p += C * C
        ob = w[p : p + C]; p += C
        z = _causal_conv(h, cw, d) + cb[:, None] + mw @ x[None, :]
        a = np.where(z > 0, z, s.slope * z)
        head += a
        h = h + ow @ a + ob[:, None]
    hw = w[p : p + C * s.head_k].reshape(1, C, s.head_k); p += C * s.head_k
    hb = w[p]; p += 1
    hs = w[p]; p += 1
    assert p == len(w)
    y = _causal_conv(head, hw, 1)[0] + hb
    y = y * hs
    if return_internals:
        return y, dict(head_scale=hs)
    return y


def receptive_field(s: WaveNetSub) -> int:
    return 1 + sum((k - 1) * d for k, d in zip(s.kernel_sizes, s.dilations)) + (s.head_k - 1)
