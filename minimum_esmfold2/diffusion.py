"""Diffusion transformer and structure head for ESMFold2."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attention import AttentionPairBias, InferenceCache
from .configs import ESMFold2Config
from .feedforward import ConditionedTransitionBlock, FourierEmbedding, TransitionLayer
from .utils import _seed_context, gather_rep_atom_coords


class DiffusionTransformer(nn.Module):
    """Diffusion denoising transformer with attention pair bias."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        num_blocks: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        d_cond = d_cond or d_model

        self.attn_blocks = nn.ModuleList(
            [
                AttentionPairBias(
                    d_model=d_model,
                    d_pair=d_pair,
                    num_heads=num_heads,
                    d_cond=d_cond,
                    use_conditioning=use_conditioning,
                )
                for _ in range(num_blocks)
            ]
        )
        self.transition_blocks = nn.ModuleList(
            [
                ConditionedTransitionBlock(
                    d_model=d_model,
                    d_cond=d_cond,
                    transition_multiplier=transition_multiplier,
                    use_conditioning=use_conditioning,
                )
                for _ in range(num_blocks)
            ]
        )

    def set_kernel_backend(self, backend: str | None) -> None:
        for attn in self.attn_blocks:
            cast(AttentionPairBias, attn).set_kernel_backend(backend)

    def forward(
        self,
        a: Tensor,
        s: Tensor | None,
        z: Tensor,
        beta: Tensor | float = 0.0,
        attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_intermediates: bool = False,
    ) -> tuple[Tensor, list[Tensor]]:
        # a: (b, n, d_token); z: (b, n, n, d_pair)
        intermediates: list[Tensor] = []
        token_states = a
        for attn, transition in zip(self.attn_blocks, self.transition_blocks):
            token_states = token_states + attn(
                token_states,
                s,
                z,
                beta,
                attention_mask=attention_mask,
                num_diffusion_samples=num_diffusion_samples,
            )
            token_states = token_states + transition(token_states, s)
            if return_intermediates:
                intermediates.append(token_states)
        return token_states, intermediates


class DiffusionConditioning(nn.Module):
    """Conditions pair and single representations on noise timestep."""

    def __init__(
        self,
        c_z: int = 256,
        c_s: int = 768,
        c_s_inputs: int = 451,
        sigma_data: float = 16.0,
        fourier_dim: int = 256,
        transition_multiplier: int = 2,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.sigma_data = float(sigma_data)
        self.c_z = c_z
        self.c_s = c_s
        self.c_s_inputs = c_s_inputs

        self.z_input_norm = nn.LayerNorm(2 * c_z, eps=layer_norm_eps)
        self.z_proj = nn.Linear(2 * c_z, c_z, bias=False)
        self.z_transitions = nn.ModuleList(
            [
                TransitionLayer(c_z, n=transition_multiplier, eps=layer_norm_eps)
                for _ in range(2)
            ]
        )

        self.s_input_norm = nn.LayerNorm(c_s_inputs, eps=layer_norm_eps)
        self.s_proj = nn.Linear(c_s_inputs, c_s, bias=False)
        self.fourier = FourierEmbedding(fourier_dim)
        self.noise_norm = nn.LayerNorm(fourier_dim, eps=layer_norm_eps)
        self.noise_proj = nn.Linear(fourier_dim, c_s, bias=False)
        self.s_transitions = nn.ModuleList(
            [
                TransitionLayer(c_s, n=transition_multiplier, eps=layer_norm_eps)
                for _ in range(2)
            ]
        )

    def forward(
        self,
        t_hat: Tensor,
        s_inputs: Tensor,
        s_trunk: Tensor | None,
        z_trunk: Tensor,
        relative_position_encoding: Tensor,
        sigma_data: float | None = None,
        num_diffusion_samples: int = 1,
        inference_cache: InferenceCache | None = None,
    ) -> tuple[Tensor, Tensor]:
        sigma = self.sigma_data if sigma_data is None else float(sigma_data)
        base_batch = z_trunk.shape[0]
        target_batch = base_batch * num_diffusion_samples

        # Pair conditioning is invariant across diffusion steps.
        if inference_cache is not None and "z" in inference_cache:
            z = inference_cache["z"]
        else:
            relative_encoding_f32 = relative_position_encoding.to(dtype=torch.float32)
            z = torch.cat(
                [z_trunk.to(dtype=torch.float32), relative_encoding_f32], dim=-1
            )
            z = self.z_proj(self.z_input_norm(z))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                for block in self.z_transitions:
                    z = z + block(z)
            if inference_cache is not None:
                inference_cache["z"] = z

        expanded_s_inputs = s_inputs
        if expanded_s_inputs.shape[0] != target_batch:
            expanded_s_inputs = expanded_s_inputs.repeat_interleave(
                num_diffusion_samples, 0
            )

        s = self.s_proj(
            self.s_input_norm(expanded_s_inputs.to(dtype=torch.float32))
        )

        t = torch.as_tensor(t_hat, dtype=torch.float32, device=s.device).reshape(-1)
        if t.numel() == 1:
            t = t.expand(target_batch)
        elif t.shape[0] != target_batch:
            t = t.repeat_interleave(num_diffusion_samples, 0)
        t_noise = 0.25 * torch.log((t / sigma).clamp(min=1e-20))
        noise_embedding = self.fourier(t_noise)
        noise_embedding = self.noise_proj(self.noise_norm(noise_embedding))
        s = s + noise_embedding.unsqueeze(1)

        for block in self.s_transitions:
            s = s + block(s)

        return s, z


class DiffusionModule(nn.Module):
    """Diffusion denoising module for structure prediction."""

    def __init__(
        self,
        c_atom: int = 128,
        c_token: int = 768,
        c_z: int = 256,
        c_s_inputs: int = 451,
        sigma_data: float = 16.0,
        fourier_dim: int = 256,
        atom_num_blocks: int = 3,
        atom_num_heads: int = 4,
        token_num_blocks: int = 12,
        token_num_heads: int = 16,
        transition_multiplier: int = 2,
        swa_window_size: int = 128,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        from .blocks import ESMFold2AtomDecoder, ESMFold2AtomEncoder

        self.sigma_data = float(sigma_data)

        self.conditioning = DiffusionConditioning(
            c_z=c_z,
            c_s=c_token,  # conditioning s output is c_token
            c_s_inputs=c_s_inputs,
            sigma_data=sigma_data,
            fourier_dim=fourier_dim,
            transition_multiplier=transition_multiplier,
        )

        self.atom_encoder = ESMFold2AtomEncoder(
            d_atom=c_atom,
            d_token=c_token,
            n_blocks=atom_num_blocks,
            n_heads=atom_num_heads,
            swa_window_size=swa_window_size,
            expansion_ratio=2,
            structure_prediction=True,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=n_uid_rope_pairs,
            uid_rope_base_frequency=uid_rope_base_frequency,
        )

        self.atom_decoder = ESMFold2AtomDecoder(
            d_atom=c_atom,
            d_token=c_token,
            n_blocks=atom_num_blocks,
            n_heads=atom_num_heads,
            swa_window_size=swa_window_size,
            expansion_ratio=2,
            spatial_rope_base_frequency=spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=n_uid_rope_pairs,
            uid_rope_base_frequency=uid_rope_base_frequency,
        )

        self.s_to_token = nn.Linear(c_token, c_token, bias=False)
        nn.init.zeros_(self.s_to_token.weight)

        self.token_transformer = DiffusionTransformer(
            d_model=c_token,
            d_pair=c_z,
            num_heads=token_num_heads,
            num_blocks=token_num_blocks,
            d_cond=c_token,
            transition_multiplier=transition_multiplier,
            use_conditioning=True,
        )

        self.s_step_norm = nn.LayerNorm(c_token)
        self.token_norm = nn.LayerNorm(c_token)

    def set_kernel_backend(self, backend: str | None) -> None:
        self.token_transformer.set_kernel_backend(backend)

    def forward(
        self,
        x_noisy: Tensor,
        t_hat: Tensor,
        ref_pos: Tensor,
        ref_charge: Tensor,
        ref_mask: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        tok_idx: Tensor,
        s_inputs: Tensor,
        s_trunk: Tensor | None,
        z_trunk: Tensor,
        relative_position_encoding: Tensor,
        asym_id: Tensor,
        residue_index: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
        sym_id: Tensor,
        sigma_data: float | None = None,
        token_attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        return_token_repr: bool = False,
        return_atom_repr: bool = False,
        inference_cache: InferenceCache | None = None,
    ) -> dict[str, Tensor | None]:
        # x_noisy: (b, n_atom, 3)
        batch_size = x_noisy.shape[0]
        sigma = self.sigma_data if sigma_data is None else float(sigma_data)
        t = torch.as_tensor(t_hat, dtype=torch.float32, device=x_noisy.device).reshape(
            -1
        )
        if t.numel() == 1:
            t = t.expand(batch_size)

        s, z = self.conditioning(
            t_hat=t,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            relative_position_encoding=relative_position_encoding,
            sigma_data=sigma,
            num_diffusion_samples=num_diffusion_samples,
            inference_cache=inference_cache,
        )

        coordinate_scale = torch.sqrt(t * t + sigma * sigma)
        normalized_noisy_coords = x_noisy / coordinate_scale[:, None, None]

        token_states, q_skip, c_skip, p_skip, encoder_intermediates = self.atom_encoder(
            ref_pos=ref_pos,
            atom_attention_mask=ref_mask,
            ref_space_uid=ref_space_uid,
            ref_charge=ref_charge,
            ref_element=ref_element,
            ref_atom_name_chars=ref_atom_name_chars,
            atom_to_token=tok_idx,
            r_l=normalized_noisy_coords,
            s_i=s_trunk,
            num_diffusion_samples=num_diffusion_samples,
            return_intermediates=return_atom_repr,
            inference_cache=inference_cache,
        )

        token_states = token_states + self.s_to_token(self.s_step_norm(s))

        token_states, _ = self.token_transformer(
            token_states,
            s,
            z,
            beta=0.0,
            attention_mask=token_attention_mask,
            num_diffusion_samples=num_diffusion_samples,
        )

        token_states = self.token_norm(token_states)

        coordinate_update, decoder_intermediates = self.atom_decoder(
            a_i=token_states,
            q_l=q_skip,
            c_l=c_skip,
            p_lm=p_skip,
            atom_to_token=tok_idx,
            atom_attention_mask=ref_mask,
            num_diffusion_samples=num_diffusion_samples,
            return_intermediates=return_atom_repr,
        )

        sigma2 = sigma * sigma
        t2 = t * t
        denoised_coords = (sigma2 / (sigma2 + t2))[:, None, None] * x_noisy
        denoised_coords = denoised_coords + (
            (sigma * t) / torch.sqrt(sigma2 + t2)
        )[:, None, None] * coordinate_update

        atom_intermediates: Tensor | None = None
        if return_atom_repr:
            all_intermediates = encoder_intermediates + decoder_intermediates
            if all_intermediates:
                atom_intermediates = torch.stack(all_intermediates, dim=2)

        return {
            "x_denoised": denoised_coords,
            "token_repr": token_states if return_token_repr else None,
            "atom_intermediates": atom_intermediates,
        }


class DiffusionStructureHead(nn.Module):
    """Run the structure denoiser and its inference-time sampler."""

    def __init__(self, config: ESMFold2Config) -> None:
        super().__init__()
        diffusion_config = config.structure_head.diffusion_module
        atom_config = config.inputs.atom_encoder
        structure_config = config.structure_head

        self.diffusion_module = DiffusionModule(
            c_atom=diffusion_config.c_atom,
            c_token=diffusion_config.c_token,
            c_z=diffusion_config.c_z,
            c_s_inputs=diffusion_config.c_s_inputs,
            sigma_data=diffusion_config.sigma_data,
            fourier_dim=diffusion_config.fourier_dim,
            atom_num_blocks=diffusion_config.atom_num_blocks,
            atom_num_heads=diffusion_config.atom_num_heads,
            token_num_blocks=diffusion_config.token_num_blocks,
            token_num_heads=diffusion_config.token_num_heads,
            transition_multiplier=diffusion_config.transition_multiplier,
            swa_window_size=atom_config.swa_window_size,
            spatial_rope_base_frequency=atom_config.spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=atom_config.n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=atom_config.n_uid_rope_pairs,
            uid_rope_base_frequency=atom_config.uid_rope_base_frequency,
        )

        self.sigma_data = diffusion_config.sigma_data
        self.gamma_0 = structure_config.gamma_0
        self.gamma_min = structure_config.gamma_min
        self.noise_scale = structure_config.noise_scale
        self.step_scale = structure_config.step_scale
        self.inference_s_max = structure_config.inference_s_max
        self.inference_s_min = structure_config.inference_s_min
        self.inference_p = structure_config.inference_p
        self.inference_num_steps = structure_config.inference_num_steps

    def set_kernel_backend(self, backend: str | None) -> None:
        self.diffusion_module.set_kernel_backend(backend)

    def inference_noise_schedule(
        self, num_steps: int | None = None, device: torch.device | None = None
    ) -> Tensor:
        """Karras power-law noise schedule."""
        steps = self.inference_num_steps if num_steps is None else int(num_steps)
        if steps == 1:
            return torch.tensor(
                [self.inference_s_max * self.sigma_data, 0.0],
                device=device,
                dtype=torch.float32,
            )
        power = float(self.inference_p)
        inverse_power = 1.0 / power
        step_indices = torch.arange(steps, device=device, dtype=torch.float32)
        schedule_base = self.inference_s_max**inverse_power + (
            step_indices / (steps - 1)
        ) * (
            self.inference_s_min**inverse_power
            - self.inference_s_max**inverse_power
        )
        schedule = self.sigma_data * schedule_base.pow(power)
        return F.pad(schedule, (0, 1), value=0.0)

    @staticmethod
    def _random_rotations(n: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        quaternions = torch.randn((n, 4), dtype=dtype, device=device)
        quaternion_norms = torch.sqrt((quaternions * quaternions).sum(dim=1))
        signed_norms = torch.where(
            quaternions[:, 0] < 0, -quaternion_norms, quaternion_norms
        )
        quaternions = quaternions / signed_norms[:, None]
        r, i, j, k = torch.unbind(quaternions, dim=-1)
        two_s = 2.0 / (quaternions * quaternions).sum(dim=-1)
        return torch.stack(
            (
                1 - two_s * (j * j + k * k),
                two_s * (i * j - k * r),
                two_s * (i * k + j * r),
                two_s * (i * j + k * r),
                1 - two_s * (i * i + k * k),
                two_s * (j * k - i * r),
                two_s * (i * k - j * r),
                two_s * (j * k + i * r),
                1 - two_s * (i * i + j * j),
            ),
            dim=-1,
        ).reshape(n, 3, 3)

    def _center_random_augmentation(
        self, x: Tensor, atom_mask: Tensor, second_coords: Tensor | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """Center coordinates, then apply a random rigid transformation."""
        # x: (b, n_atom, 3); atom_mask: (b, n_atom)
        batch_size = x.shape[0]
        expanded_mask = atom_mask.unsqueeze(-1)
        atom_count = expanded_mask.sum(dim=1, keepdim=True).clamp(min=1)
        centroid = (x * expanded_mask).sum(dim=1, keepdim=True) / atom_count
        x = x - centroid
        if second_coords is not None:
            second_coords = second_coords - centroid

        rotations = self._random_rotations(batch_size, x.dtype, x.device)
        x = torch.einsum("bmd,bds->bms", x, rotations)
        if second_coords is not None:
            second_coords = torch.einsum("bmd,bds->bms", second_coords, rotations)

        translation = torch.randn_like(x[:, 0:1, :])
        x = x + translation
        if second_coords is not None:
            second_coords = second_coords + translation
        return x, second_coords

    @staticmethod
    def _weighted_rigid_align(
        x: Tensor, x_gt: Tensor, w: Tensor, mask: Tensor
    ) -> Tensor:
        """Kabsch alignment: align x to x_gt with weights w."""
        # x, x_gt: (b, n, 3); w, mask: (b, n)
        weights = (mask * w).unsqueeze(-1)  # (b, n, 1)
        total_weight = weights.sum(dim=-2, keepdim=True).clamp(min=1e-8)
        centroid = (x * weights).sum(dim=-2, keepdim=True) / total_weight
        target_centroid = (
            (x_gt * weights).sum(dim=-2, keepdim=True) / total_weight
        )
        centered_coords = x - centroid
        centered_target = x_gt - target_centroid
        covariance = torch.einsum(
            "bni,bnj->bij",
            weights * centered_target,
            centered_coords,
        )
        covariance_fp32 = covariance.float()  # (b, 3, 3)
        left_vectors, _, right_vectors_t = torch.linalg.svd(
            covariance_fp32,
            driver="gesvd" if covariance_fp32.is_cuda else None,
        )
        orientation = torch.linalg.det(left_vectors @ right_vectors_t)
        ones = torch.ones_like(orientation)
        rotation = (
            left_vectors
            @ torch.diag_embed(torch.stack([ones, ones, orientation], dim=-1))
            @ right_vectors_t
        ).to(
            covariance.dtype
        )
        return centered_coords @ rotation.transpose(-1, -2) + target_centroid

    @torch.inference_mode()
    def sample(
        self,
        z_trunk: Tensor,
        s_inputs: Tensor,
        s_trunk: Tensor | None,
        relative_position_encoding: Tensor,
        ref_pos: Tensor,
        ref_charge: Tensor,
        ref_mask: Tensor,
        ref_element: Tensor,
        ref_atom_name_chars: Tensor,
        ref_space_uid: Tensor,
        tok_idx: Tensor,
        asym_id: Tensor,
        residue_index: Tensor,
        entity_id: Tensor,
        token_index: Tensor,
        sym_id: Tensor,
        token_attention_mask: Tensor | None = None,
        num_diffusion_samples: int = 1,
        num_sampling_steps: int | None = None,
        max_inference_sigma: float | None = 256.0,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        return_atom_repr: bool = False,
        use_inference_cache: bool = True,
        denoising_early_exit_rmsd: float | None = None,
    ) -> dict[str, Tensor | None]:
        """Diffusion sampling (Algorithm 18).

        ``num_sampling_steps`` is the number of denoising steps actually run.
        When ``max_inference_sigma`` is set, the Karras schedule built with
        ``num_sampling_steps`` entries would lose its high-sigma tail to the cap,
        so we inflate the underlying schedule length here to land back at the
        requested step count post-truncation.
        """
        n_atoms = tok_idx.shape[1]
        device = s_inputs.device
        target_batch = s_inputs.shape[0] * num_diffusion_samples

        inference_cache: InferenceCache | None = (
            {} if use_inference_cache else None
        )

        steps = (
            self.inference_num_steps
            if num_sampling_steps is None
            else int(num_sampling_steps)
        )

        schedule = self.inference_noise_schedule(steps, device)
        if max_inference_sigma is not None:
            schedule = schedule[schedule <= float(max_inference_sigma)]
            schedule = F.pad(schedule, (1, 0), value=float(max_inference_sigma))

        sampling_noise_scale = (
            self.noise_scale if noise_scale is None else float(noise_scale)
        )
        sampling_step_scale = (
            self.step_scale if step_scale is None else float(step_scale)
        )

        x = schedule[0] * torch.randn(
            target_batch, n_atoms, 3, device=device, dtype=torch.float32
        )
        atom_mask = ref_mask.repeat_interleave(num_diffusion_samples, 0).float()

        gammas = torch.where(
            schedule > self.gamma_min,
            torch.full_like(schedule, self.gamma_0),
            torch.zeros_like(schedule),
        )

        x_denoised_prev: Tensor | None = None
        token_repr: Tensor | None = None
        diff_atom_intermediates: Tensor | None = None

        step_pairs = list(zip(schedule[:-1], schedule[1:], gammas[1:]))
        num_steps = len(step_pairs)

        for step_idx, (sigma_tm, sigma_t, gamma) in enumerate(step_pairs):
            x, x_denoised_prev = self._center_random_augmentation(
                x, atom_mask, second_coords=x_denoised_prev
            )

            sigma_tm_val = float(sigma_tm.item())
            t_hat_val = sigma_tm_val * (1.0 + float(gamma.item()))
            eps_std = sampling_noise_scale * max(
                t_hat_val**2 - sigma_tm_val**2, 0.0
            ) ** 0.5
            x_noisy = x + eps_std * torch.randn_like(x)

            is_last_step = step_idx == num_steps - 1
            request_atom_repr = return_atom_repr and (
                is_last_step or denoising_early_exit_rmsd is not None
            )

            denoising_output = self.diffusion_module(
                x_noisy=x_noisy,
                t_hat=torch.full(
                    (target_batch,), t_hat_val, device=device, dtype=torch.float32
                ),
                ref_pos=ref_pos,
                ref_charge=ref_charge,
                ref_mask=ref_mask,
                ref_element=ref_element,
                ref_atom_name_chars=ref_atom_name_chars,
                ref_space_uid=ref_space_uid,
                tok_idx=tok_idx,
                s_inputs=s_inputs,
                s_trunk=s_trunk,
                z_trunk=z_trunk,
                relative_position_encoding=relative_position_encoding,
                asym_id=asym_id,
                residue_index=residue_index,
                entity_id=entity_id,
                token_index=token_index,
                sym_id=sym_id,
                token_attention_mask=token_attention_mask,
                num_diffusion_samples=num_diffusion_samples,
                return_token_repr=True,
                return_atom_repr=request_atom_repr,
                inference_cache=inference_cache,
            )

            x_denoised = denoising_output["x_denoised"]
            token_repr = denoising_output["token_repr"]
            if request_atom_repr:
                diff_atom_intermediates = denoising_output.get("atom_intermediates")

            # Align the noisy state to the current denoised prediction.
            with torch.autocast(device_type="cuda", enabled=False):
                x_noisy = self._weighted_rigid_align(
                    x_noisy.float(), x_denoised.float(), atom_mask, atom_mask
                )
            x_noisy = x_noisy.to(dtype=x_denoised.dtype)

            sigma_t_val = float(sigma_t.item())
            denoised_over_sigma = (x_noisy - x_denoised) / t_hat_val
            x = x_noisy + sampling_step_scale * (
                sigma_t_val - t_hat_val
            ) * denoised_over_sigma

            # Stop once consecutive denoised predictions converge.
            if (
                denoising_early_exit_rmsd is not None
                and x_denoised_prev is not None
                and step_idx >= 1
            ):
                with torch.autocast(device_type="cuda", enabled=False):
                    aligned_previous = self._weighted_rigid_align(
                        x_denoised_prev.float(),
                        x_denoised.float(),
                        atom_mask,
                        atom_mask,
                    )
                coordinate_delta = (
                    x_denoised.float() - aligned_previous
                ) * atom_mask.unsqueeze(-1)
                per_sample_rmsd = (
                    coordinate_delta.pow(2).sum(dim=(-1, -2))
                    / atom_mask.sum(dim=-1).clamp(min=1)
                ).sqrt()
                if per_sample_rmsd.max().item() < denoising_early_exit_rmsd:
                    x = x_denoised
                    x_denoised_prev = x_denoised
                    break

            x_denoised_prev = x_denoised

        result: dict[str, Tensor | None] = {
            "sample_atom_coords": x,
            "diff_token_repr": token_repr,
        }
        if return_atom_repr:
            result["diff_atom_intermediates"] = diff_atom_intermediates
        return result

