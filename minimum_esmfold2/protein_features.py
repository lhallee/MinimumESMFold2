# coding=utf-8
# Copyright 2026 Biohub. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Self-contained protein featurization for ESMFold2 inference.

The constants live in `minimum_esmfold2.constants` so this file can stay
focused on the feature-building contract and PDB rendering.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from .constants import (
    ESM_PROTEIN_VOCAB,
    MOL_TYPE_PROTEIN,
    PROTEIN_1TO3,
    PROTEIN_CHARGED_ATOMS,
    PROTEIN_HEAVY_ATOMS,
    PROTEIN_REF_POS,
    PROTEIN_RESIDUE_TO_RES_TYPE,
    PROTEIN_UNK_RES_TYPE,
    _PROTEIN_ELEMENT_TO_ATOMIC_NUM,
)


def _encode_atom_name(name: str) -> list[int]:
    padded = name.ljust(4)[:4]
    return [ord(c) - 32 if c != " " else 0 for c in padded]


def prepare_protein_features(sequence: str) -> dict[str, Tensor]:
    """Featurize a single protein sequence for ``ESMFold2Model.forward``.

    Returns the same keys with the same dtypes/shapes as
    ``ESMFold2InputBuilder.prepare_input(StructurePredictionInput(...))``
    restricted to a single-chain protein with no MSA, modifications,
    distogram conditioning, or covalent bonds. All tensors have a
    leading batch dim of 1; the caller is responsible for moving them
    to the model device.
    """
    if not sequence:
        raise ValueError("sequence must be non-empty")

    res_3letter = [PROTEIN_1TO3.get(c, "UNK") for c in sequence]
    L = len(sequence)

    token_atom_starts: list[int] = []
    atom_records: list[tuple[int, str, str, int, tuple[float, float, float]]] = []
    res_type_vals: list[int] = []
    input_id_vals: list[int] = []
    distogram_rep_atom_idx: list[int] = []

    atom_cursor = 0
    for t_idx, (letter, res_3) in enumerate(zip(sequence, res_3letter)):
        atom_names = PROTEIN_HEAVY_ATOMS[res_3]
        res_type = PROTEIN_RESIDUE_TO_RES_TYPE.get(res_3, PROTEIN_UNK_RES_TYPE)
        input_id = ESM_PROTEIN_VOCAB.get(letter, ESM_PROTEIN_VOCAB["X"])

        token_atom_starts.append(atom_cursor)
        for name in atom_names:
            charge = PROTEIN_CHARGED_ATOMS.get((res_3, name), 0)
            element = name[0]  # protein heavy atoms are all single-letter C/N/O/S
            ref_pos = PROTEIN_REF_POS[res_3][name]
            atom_records.append((t_idx, name, element, charge, ref_pos))
            atom_cursor += 1

        rep_name = "CB" if "CB" in atom_names else "CA"
        distogram_rep_atom_idx.append(
            token_atom_starts[t_idx] + atom_names.index(rep_name)
        )

        res_type_vals.append(res_type)
        input_id_vals.append(input_id)

    n_real_atoms = len(atom_records)
    n_atoms = math.ceil(n_real_atoms / 32) * 32 if n_real_atoms > 0 else 32

    ref_pos = torch.zeros(n_atoms, 3, dtype=torch.float32)
    ref_element = torch.zeros(n_atoms, dtype=torch.int64)
    ref_charge = torch.zeros(n_atoms, dtype=torch.int8)
    ref_atom_name_chars = torch.zeros(n_atoms, 4, dtype=torch.int64)
    ref_space_uid = torch.zeros(n_atoms, dtype=torch.int64)
    atom_attention_mask = torch.zeros(n_atoms, dtype=torch.bool)
    atom_to_token = torch.zeros(n_atoms, dtype=torch.int64)

    for i, (t_idx, name, element, charge, pos) in enumerate(atom_records):
        ref_pos[i] = torch.tensor(pos, dtype=torch.float32)
        ref_element[i] = _PROTEIN_ELEMENT_TO_ATOMIC_NUM[element]
        ref_charge[i] = charge
        ref_atom_name_chars[i] = torch.tensor(
            _encode_atom_name(name), dtype=torch.int64
        )
        ref_space_uid[i] = t_idx
        atom_attention_mask[i] = True
        atom_to_token[i] = t_idx

    token_index = torch.arange(L, dtype=torch.int64)
    residue_index = torch.arange(L, dtype=torch.int64)
    asym_id = torch.zeros(L, dtype=torch.int64)
    sym_id = torch.zeros(L, dtype=torch.int64)
    entity_id = torch.ones(L, dtype=torch.int64)
    mol_type = torch.full((L,), MOL_TYPE_PROTEIN, dtype=torch.int64)
    res_type = torch.tensor(res_type_vals, dtype=torch.int64)
    input_ids = torch.tensor(input_id_vals, dtype=torch.int64)
    token_bonds = torch.zeros(L, L, 1, dtype=torch.float32)
    token_attention_mask = torch.ones(L, dtype=torch.bool)
    distogram_atom_idx = torch.tensor(distogram_rep_atom_idx, dtype=torch.int64)

    # Single-sequence MSA: depth 1, row 0 is the sequence itself.
    msa = res_type.unsqueeze(0)
    msa_attention_mask = torch.ones(1, L, dtype=torch.bool)
    has_deletion = torch.zeros(1, L, dtype=torch.bool)
    deletion_value = torch.zeros(1, L, dtype=torch.float32)
    deletion_mean = torch.zeros(L, dtype=torch.float32)

    features = {
        "token_index": token_index,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "sym_id": sym_id,
        "entity_id": entity_id,
        "mol_type": mol_type,
        "res_type": res_type,
        "input_ids": input_ids,
        "token_bonds": token_bonds,
        "token_attention_mask": token_attention_mask,
        "ref_pos": ref_pos,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
        "atom_attention_mask": atom_attention_mask,
        "atom_to_token": atom_to_token,
        "distogram_atom_idx": distogram_atom_idx,
        "msa": msa,
        "msa_attention_mask": msa_attention_mask,
        "has_deletion": has_deletion,
        "deletion_value": deletion_value,
        "deletion_mean": deletion_mean,
    }
    return {k: v.unsqueeze(0) for k, v in features.items()}


_RES_TYPE_TO_3LETTER: dict[int, str] = {
    res_type: three_letter
    for three_letter, res_type in PROTEIN_RESIDUE_TO_RES_TYPE.items()
}
_RES_TYPE_TO_3LETTER[PROTEIN_UNK_RES_TYPE] = "UNK"

OUTPUT_TO_PDB_FEATURE_KEYS: tuple[str, ...] = (
    "res_type",
    "atom_to_token",
    "ref_atom_name_chars",
    "atom_attention_mask",
    "token_attention_mask",
    "residue_index",
)


def output_to_pdb(output: dict) -> str:
    """Render a protein-only ESMFold2 output dict as a PDB string."""
    try:
        from transformers.models.esm.openfold_utils import OFProtein, to_pdb
        from transformers.models.esm.openfold_utils import residue_constants as rc
    except ImportError as exc:
        raise ImportError(
            "PDB rendering requires the Biohub Transformers fork with "
            "transformers.models.esm.openfold_utils available."
        ) from exc

    coords = output["sample_atom_coords"]
    if coords.dim() == 4:
        coords = coords[:, 0]
    coords_np = coords.detach().cpu().numpy()[0]

    plddt = output["plddt"].detach().cpu().numpy()[0]
    atom_to_token = output["atom_to_token"].detach().cpu().numpy()
    ref_chars = output["ref_atom_name_chars"].detach().cpu().numpy()
    res_type = output["res_type"].detach().cpu().numpy()
    token_mask = output["token_attention_mask"].detach().cpu().numpy().astype(bool)
    atom_mask_in = output["atom_attention_mask"].detach().cpu().numpy().astype(bool)
    residue_index_arr = output["residue_index"].detach().cpu().numpy()

    if atom_to_token.ndim == 2:
        atom_to_token = atom_to_token[0]
        ref_chars = ref_chars[0]
        res_type = res_type[0]
        token_mask = token_mask[0]
        atom_mask_in = atom_mask_in[0]
        residue_index_arr = residue_index_arr[0]

    valid_tokens = np.where(token_mask)[0]
    n_res = valid_tokens.shape[0]

    aatype = np.full(n_res, rc.restype_order_with_x["X"], dtype=np.int64)
    for new_idx, token_idx in enumerate(valid_tokens):
        three = _RES_TYPE_TO_3LETTER.get(int(res_type[token_idx]))
        if three is not None and three != "UNK":
            one = rc.restype_3to1.get(three, "X")
            aatype[new_idx] = rc.restype_order_with_x[one]

    atom_positions = np.zeros((n_res, 37, 3), dtype=np.float32)
    atom_mask = np.zeros((n_res, 37), dtype=np.float32)
    b_factors = np.zeros((n_res, 37), dtype=np.float32)
    token_to_output_idx = {
        int(token_idx): i for i, token_idx in enumerate(valid_tokens)
    }

    for atom_idx in range(atom_to_token.shape[0]):
        if not atom_mask_in[atom_idx]:
            continue
        token_idx = int(atom_to_token[atom_idx])
        output_idx = token_to_output_idx.get(token_idx)
        if output_idx is None:
            continue
        atom_name = "".join(
            chr(int(char_idx) + 32) if int(char_idx) != 0 else " "
            for char_idx in ref_chars[atom_idx]
        ).strip()
        atom37_idx = rc.atom_order.get(atom_name)
        if atom37_idx is None:
            continue
        atom_positions[output_idx, atom37_idx] = coords_np[atom_idx]
        atom_mask[output_idx, atom37_idx] = 1.0
        b_factors[output_idx, atom37_idx] = float(plddt[token_idx])

    protein = OFProtein(
        aatype=aatype,
        atom_positions=atom_positions,
        atom_mask=atom_mask,
        residue_index=residue_index_arr[valid_tokens].astype(np.int32) + 1,
        b_factors=b_factors,
    )
    return to_pdb(protein)

