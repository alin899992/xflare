# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 decoder layers: pre-norm MLA attention, then a dense MLP or the routed MoE.

Layers 0-2 are dense (``intermediate_size`` 12288, BF16). Layers 3-77 route 8 of 256 experts plus
one shared expert: ``sigmoid(gate . x)``, the ``noaux_tc`` correction bias added only for the
selection, ``norm_topk_prob`` renormalisation, then ``routed_scaling_factor`` 2.5. The routed
experts are the NVFP4 tensors the weight loader prepares; the shared expert stays BF16.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.linear import UnquantizedProjection, prepare_projection
from hyperflare_recipes.components.moe import PreparedRoutedExperts, RouterScratch

from .attention import (
    AttentionScratch,
    PreparedGlmAttention,
    triton_add_rms_norm,
    triton_rms_norm,
    triton_silu_mul,
)
from .config import ModelConfig

rms_norm = triton_rms_norm
silu_mul = triton_silu_mul
add_rms_norm = triton_add_rms_norm

MLP_SUBCHUNK = 8192


@dataclass(frozen=True)
class Scratch:
    hidden: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    router_source: torch.Tensor
    router_logits: torch.Tensor
    router: RouterScratch
    expert_source: torch.Tensor
    down: torch.Tensor
    shared_gate_up: torch.Tensor
    shared_act: torch.Tensor
    shared_down: torch.Tensor
    dense_gate_up: torch.Tensor
    dense_act: torch.Tensor
    dense_down: torch.Tensor
    output: torch.Tensor
    sample_source: torch.Tensor
    local_logits: torch.Tensor
    logits: torch.Tensor

    @classmethod
    def allocate(cls, config: ModelConfig, tokens: int, device, *, dtype=torch.bfloat16, samples: int = 1,
                 buffers=None):
        text = config.text
        top_k, hidden = config.top_k, config.hidden
        sub = min(tokens, MLP_SUBCHUNK)
        if buffers is None:
            from ignition.preparation.scratch import GraphBufferPool

            buffers = GraphBufferPool(device, chunk_bytes=2 << 20).cursor()
        zero = lambda *shape, dt=dtype: buffers.zeros(shape, dt)

        # Everything that must not overlap with the attention/MLP scratch is allocated on the
        # parent cursor before any fork.
        rope_cos = zero(tokens, config.attention(0).qk_rope_head_dim // 2, dt=torch.float32)
        rope_sin = zero(tokens, config.attention(0).qk_rope_head_dim // 2, dt=torch.float32)
        selected = zero(tokens, config.indexer_topk, dt=torch.int32)
        hidden_buf = zero(tokens, hidden)
        normalized = zero(tokens, hidden)
        router_source = zero(1, 1, dt=torch.float32)
        router_logits = zero(tokens, config.experts, dt=torch.float32)
        router = RouterScratch.allocate(tokens, device, experts=config.experts, top_k=top_k,
                                        buffers=buffers)
        sample_source = zero(samples, hidden)
        local_logits = zero(samples, config.vocabulary)
        logits = zero(samples, config.vocabulary)
        output = zero(1, 1)

        # Attention and MLP/MoE scratch never execute concurrently, so they can share the same
        # graph-buffer region through sibling forks.
        attention = AttentionScratch.allocate(
            config, tokens, device, dtype=dtype, buffers=buffers.fork(),
            cos=rope_cos, sin=rope_sin, selected=selected, topk=config.indexer_topk,
        )
        mlp_buf = buffers.fork()
        mlp_zero = lambda *shape, dt=dtype: mlp_buf.zeros(shape, dt)
        down = mlp_zero(tokens, hidden)
        shared_gate_up = mlp_zero(sub, 2 * config.moe_intermediate)
        shared_act = mlp_zero(sub, config.moe_intermediate)
        shared_down = mlp_zero(sub, hidden)
        dense_gate_up = mlp_zero(sub, 2 * config.dense_intermediate)
        dense_act = mlp_zero(sub, config.dense_intermediate)
        dense_down = mlp_zero(sub, hidden)

        return cls(
            hidden=hidden_buf,
            normalized=normalized,
            attention=attention,
            router_source=router_source,
            router_logits=router_logits,
            router=router,
            expert_source=normalized,
            down=down,
            shared_gate_up=shared_gate_up,
            shared_act=shared_act,
            shared_down=shared_down,
            dense_gate_up=dense_gate_up,
            dense_act=dense_act,
            dense_down=dense_down,
            output=output,
            sample_source=sample_source,
            local_logits=local_logits,
            logits=logits,
        )

    def rows(self, tokens: int, samples: int | None = None) -> "Scratch":
        router = self.router
        sample = slice(None) if samples is None else slice(samples)
        sub = min(tokens, self.shared_act.shape[0])
        return type(self)(
            hidden=self.hidden[:tokens], normalized=self.normalized[:tokens],
            attention=self.attention.rows(tokens),
            router_source=self.router_source, router_logits=self.router_logits[:tokens],
            router=RouterScratch(selected_logits=router.selected_logits[:tokens],
                                 ids=router.ids[:tokens], weights=router.weights[:tokens]),
            expert_source=self.normalized[:tokens],
            down=self.down[:tokens], shared_gate_up=self.shared_gate_up[:sub],
            shared_act=self.shared_act[:sub], dense_act=self.dense_act[:sub],
            shared_down=self.shared_down[:sub], dense_gate_up=self.dense_gate_up[:sub],
            dense_down=self.dense_down[:sub], output=self.output,
            sample_source=self.sample_source[sample], local_logits=self.local_logits[sample],
            logits=self.logits[sample],
        )


class PreparedGlmRouter:
    """``noaux_tc`` routing: sigmoid scores, correction bias for the selection, renorm, scaling."""

    def __init__(self, config: ModelConfig, weights, scratch: Scratch, *, session, name, workspace,
                 positions: torch.Tensor | None = None):
        self.config, self.scratch = config, scratch
        self.scaling = float(config.text["routed_scaling_factor"])
        self.top_k = config.top_k
        self.correction = weights.correction_bias.float()
        self.positions = positions
        self.projection = UnquantizedProjection(
            scratch.normalized, weights.router, scratch.router_logits, session=session, name=name)

    def __call__(self, normalized: torch.Tensor, positions: torch.Tensor | None = None) -> None:
        scratch = self.scratch
        scores = torch.sigmoid(self.projection(normalized).float())
        select = scores + self.correction
        ids = torch.topk(select, k=self.top_k, dim=-1, sorted=False).indices
        weights = scores.gather(1, ids)
        selected_logits = select.gather(1, ids)
        ids = ids.to(torch.int32)
        weights = weights.to(torch.float32)
        # norm_topk_prob: renormalise the selected scores, then apply the routed scaling.
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.scaling
        # ``_begin()`` allocates fresh metadata per call; prefer the live positions when given.
        pos = self.positions if positions is None else positions
        tokens = normalized.shape[0]
        if pos is not None and tokens > 1:
            live = (pos[:tokens] >= 0)[:, None]
            ids = torch.where(live, ids, -1).to(torch.int32)
            weights = torch.where(live, weights, 0.0).to(torch.float32)
        scratch.router.ids.copy_(ids)
        scratch.router.weights.copy_(weights)
        scratch.router.selected_logits.copy_(selected_logits)


class PreparedSharedExpert:
    """The always-on BF16/BlockFP8 expert of a routed layer."""

    def __init__(self, config: ModelConfig, weights, scratch: Scratch, *, session, name, workspace):
        self.inter = config.moe_intermediate
        self.sub_tokens = scratch.shared_act.shape[0]
        norm_sub = scratch.normalized[:self.sub_tokens]
        shared_gate_up = weights.shared_gate_up
        if isinstance(shared_gate_up, tuple):
            self.gate = prepare_projection(norm_sub, shared_gate_up[0],
                                           scratch.shared_gate_up[:, :self.inter],
                                           session=session, name=name + ".gate", workspace=workspace)
            self.up = prepare_projection(norm_sub, shared_gate_up[1],
                                         scratch.shared_gate_up[:, self.inter:],
                                         session=session, name=name + ".up", workspace=workspace)
            self.gate_up = None
        else:
            self.gate_up = prepare_projection(norm_sub, shared_gate_up, scratch.shared_gate_up,
                                              session=session, name=name + ".gate_up", workspace=workspace)
            if type(self.gate_up).__name__ == "BlockFP8Projection":
                self.gate_up = self.gate_up.functional(session=session)
            self.gate = self.up = None
        self.act = scratch.shared_act
        self.down = prepare_projection(scratch.shared_act, weights.shared_down, scratch.shared_down,
                                       session=session, name=name + ".down", workspace=workspace)
        self._down_functional = type(self.down).__name__ == "BlockFP8Projection"
        if self._down_functional:
            self.down = self.down.functional(session=session)

    def _run_chunk(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up is not None:
            act = silu_mul(self.gate_up(x), self.inter)
        else:
            gate = self.gate(x)
            up = self.up(x)
            act = torch.nn.functional.silu(gate.float()).to(torch.bfloat16) * up
        if self._down_functional:
            return self.down(act)
        # The tail chunk of a ragged split is shorter than the scratch plane.
        self.act[: act.shape[0]].copy_(act)
        return self.down(self.act[: act.shape[0]])

    def __call__(self, normalized: torch.Tensor) -> torch.Tensor:
        if normalized.shape[0] <= self.sub_tokens:
            return self._run_chunk(normalized)
        out = torch.empty_like(normalized)
        for s0 in range(0, normalized.shape[0], self.sub_tokens):
            chunk = normalized[s0:s0 + self.sub_tokens]
            rows = int(chunk.shape[0])
            if rows < self.sub_tokens:
                # The projections are prepared for exactly `sub_tokens` rows, so pad the tail
                # chunk instead of feeding it a short batch, then keep the valid rows.
                padded = torch.zeros((self.sub_tokens, chunk.shape[1]), dtype=chunk.dtype, device=chunk.device)
                padded[:rows].copy_(chunk)
                out[s0:s0 + rows].copy_(self._run_chunk(padded)[:rows])
            else:
                out[s0:s0 + self.sub_tokens].copy_(self._run_chunk(chunk))
        return out


class PreparedDenseMlp:
    """Layers 0-2 keep a plain BF16/FP8 gated MLP."""

    def __init__(self, config: ModelConfig, weights, scratch: Scratch, *, session, name, workspace):
        self.inter = config.dense_intermediate
        self.sub_tokens = scratch.dense_act.shape[0]
        norm_sub = scratch.normalized[:self.sub_tokens]
        self.gate = prepare_projection(norm_sub, weights.dense_gate_up[0],
                                       scratch.dense_gate_up[:, :self.inter],
                                       session=session, name=name + ".gate", workspace=workspace)
        self.up = prepare_projection(norm_sub, weights.dense_gate_up[1],
                                     scratch.dense_gate_up[:, self.inter:],
                                     session=session, name=name + ".up", workspace=workspace)
        self.act = scratch.dense_act
        self.down = prepare_projection(scratch.dense_act, weights.dense_down, scratch.dense_down,
                                       session=session, name=name + ".down", workspace=workspace)

    def _run_chunk(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate(x)
        up = self.up(x)
        act = torch.nn.functional.silu(gate.float()).to(torch.bfloat16) * up
        self.act[: act.shape[0]].copy_(act)
        return self.down(self.act[: act.shape[0]])

    def __call__(self, normalized: torch.Tensor) -> torch.Tensor:
        if normalized.shape[0] <= self.sub_tokens:
            return self._run_chunk(normalized)
        out = torch.empty_like(normalized)
        for s0 in range(0, normalized.shape[0], self.sub_tokens):
            chunk = normalized[s0:s0 + self.sub_tokens]
            rows = int(chunk.shape[0])
            if rows < self.sub_tokens:
                # The projections are prepared for exactly `sub_tokens` rows, so pad the tail
                # chunk instead of feeding it a short batch, then keep the valid rows.
                padded = torch.zeros((self.sub_tokens, chunk.shape[1]), dtype=chunk.dtype, device=chunk.device)
                padded[:rows].copy_(chunk)
                out[s0:s0 + rows].copy_(self._run_chunk(padded)[:rows])
            else:
                out[s0:s0 + self.sub_tokens].copy_(self._run_chunk(chunk))
        return out


class PreparedMoe:
    """Router + routed NVFP4 experts + the shared expert."""

    def __init__(self, config: ModelConfig, weights, scratch: Scratch, *, session, name, workspace,
                 positions: torch.Tensor | None = None):
        self.scratch = scratch
        self.router = PreparedGlmRouter(config, weights, scratch, session=session, name=name + ".router",
                                       workspace=workspace, positions=positions)
        self.routed = PreparedRoutedExperts(
            scratch.expert_source, weights.experts, scratch.router.ids, scratch.router.weights, scratch.down,
            session=session, name=name + ".experts", workspace=workspace,
        ).functional(session=session)
        self.shared = PreparedSharedExpert(config, weights, scratch, session=session, name=name + ".shared",
                                          workspace=workspace)

    def __call__(self, normalized: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
        scratch = self.scratch
        self.router(normalized, positions=positions)
        moe_split = getattr(self.routed, "moe_split", 1)
        if moe_split > 1:
            chunk = normalized.shape[0] // moe_split
            out_chunks = [scratch.down[i * chunk : (i + 1) * chunk] for i in range(moe_split)]
            self.routed(normalized, scratch.router.ids, scratch.router.weights,
                        router_logits=scratch.router.selected_logits, out_chunks=out_chunks)
            return scratch.down[:normalized.shape[0]] + self.shared(normalized)
        # The hybrid (CPU-engine) routed experts take their routes explicitly.
        if getattr(self.routed, "supports_shared_overlap", False):
            return self.routed(normalized, scratch.router.ids, scratch.router.weights,
                               router_logits=scratch.router.selected_logits,
                               shared_fn=lambda: self.shared(normalized))
        routed = self.routed(normalized, scratch.router.ids, scratch.router.weights,
                             router_logits=scratch.router.selected_logits)
        return routed + self.shared(normalized)


class PreparedGlmDecoderLayer:
    """One GLM-5.3 layer: pre-norm attention, residual, pre-norm MLP or MoE, residual."""

    def __init__(self, config: ModelConfig, weights, layer: int, scratch: Scratch, cache,
                 index_cache: torch.Tensor | None = None, *,
                 session, name, workspace, buffers, mode, caps, positions, page_table, lengths, starts,
                 token_page_table=None):
        text = config.text
        self.eps = float(text["rms_norm_eps"])
        self.scratch, self.layer = scratch, layer
        self.input_norm = weights.input_norm
        self.post_attention_norm = weights.post_attention_norm
        self.attention = PreparedGlmAttention(
            config, weights, layer, cache, session=session, name=name + ".attn", workspace=workspace,
            buffers=buffers, mode=mode, caps=caps, eps=self.eps, scratch=scratch.attention,
            positions=positions, page_table=page_table, lengths=lengths, starts=starts,
            token_page_table=token_page_table, index_cache=index_cache)
        if layer < config.dense_layers:
            self.mlp = PreparedDenseMlp(config, weights, scratch, session=session, name=name + ".mlp",
                                        workspace=workspace)
        else:
            self.mlp = PreparedMoe(config, weights, scratch, session=session, name=name + ".moe",
                                   workspace=workspace, positions=positions)

    def __call__(self, hidden: torch.Tensor, metadata=None,
                 cache_seqlens: torch.Tensor | None = None,
                 slot_indices: torch.Tensor | None = None,
                 row_cache_lengths: torch.Tensor | None = None,
                 row_selected_lengths: torch.Tensor | None = None) -> torch.Tensor:
        scratch = self.scratch
        h_in = hidden.view_as(scratch.hidden)
        rms_norm(h_in, self.input_norm, self.eps, out=scratch.normalized)
        attended = self.attention.run(
            scratch.normalized, metadata, cache_seqlens,
            slot_indices=slot_indices,
            row_cache_lengths=row_cache_lengths,
            row_selected_lengths=row_selected_lengths,
        ).view_as(scratch.hidden)
        hidden, _ = add_rms_norm(
            h_in, attended, self.post_attention_norm, self.eps,
            out_hidden=scratch.hidden, out_norm=scratch.normalized,
        )
        if isinstance(self.mlp, PreparedMoe):
            positions = None if metadata is None else metadata.positions
            mlp_out = self.mlp(scratch.normalized, positions=positions)
        else:
            mlp_out = self.mlp(scratch.normalized)
        return (hidden + mlp_out).view_as(hidden)
