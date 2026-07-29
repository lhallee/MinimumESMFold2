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
    return [ord(char) - 32 if char != " " else 0 for char in padded]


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

    residue_names = [PROTEIN_1TO3.get(letter, "UNK") for letter in sequence]
    n_tokens = len(sequence)  # l

    token_atom_starts: list[int] = []
    atom_records: list[tuple[int, str, str, int, tuple[float, float, float]]] = []
    res_type_vals: list[int] = []
    input_id_vals: list[int] = []
    distogram_rep_atom_idx: list[int] = []

    atom_cursor = 0
    for token_idx, (letter, residue_name) in enumerate(
        zip(sequence, residue_names)
    ):
        atom_names = PROTEIN_HEAVY_ATOMS[residue_name]
        res_type = PROTEIN_RESIDUE_TO_RES_TYPE.get(
            residue_name, PROTEIN_UNK_RES_TYPE
        )
        input_id = ESM_PROTEIN_VOCAB.get(letter, ESM_PROTEIN_VOCAB["X"])

        token_atom_starts.append(atom_cursor)
        for name in atom_names:
            charge = PROTEIN_CHARGED_ATOMS.get((residue_name, name), 0)
            element = name[0]  # protein heavy atoms are all single-letter C/N/O/S
            reference_position = PROTEIN_REF_POS[residue_name][name]
            atom_records.append(
                (token_idx, name, element, charge, reference_position)
            )
            atom_cursor += 1

        rep_name = "CB" if "CB" in atom_names else "CA"
        distogram_rep_atom_idx.append(
            token_atom_starts[token_idx] + atom_names.index(rep_name)
        )

        res_type_vals.append(res_type)
        input_id_vals.append(input_id)

    n_real_atoms = len(atom_records)
    n_atoms = (
        math.ceil(n_real_atoms / 32) * 32 if n_real_atoms > 0 else 32
    )  # a, padded to 32 atoms

    ref_pos = torch.zeros(n_atoms, 3, dtype=torch.float32)  # (a, 3)
    ref_element = torch.zeros(n_atoms, dtype=torch.int64)  # (a,)
    ref_charge = torch.zeros(n_atoms, dtype=torch.int8)  # (a,)
    ref_atom_name_chars = torch.zeros(n_atoms, 4, dtype=torch.int64)  # (a, 4)
    ref_space_uid = torch.zeros(n_atoms, dtype=torch.int64)  # (a,)
    atom_attention_mask = torch.zeros(n_atoms, dtype=torch.bool)  # (a,)
    atom_to_token = torch.zeros(n_atoms, dtype=torch.int64)  # (a,)

    for atom_idx, (token_idx, name, element, charge, pos) in enumerate(
        atom_records
    ):
        ref_pos[atom_idx] = torch.tensor(pos, dtype=torch.float32)  # (3,)
        ref_element[atom_idx] = _PROTEIN_ELEMENT_TO_ATOMIC_NUM[element]  # ()
        ref_charge[atom_idx] = charge  # ()
        ref_atom_name_chars[atom_idx] = torch.tensor(
            _encode_atom_name(name), dtype=torch.int64
        )  # (4,)
        ref_space_uid[atom_idx] = token_idx  # ()
        atom_attention_mask[atom_idx] = True  # ()
        atom_to_token[atom_idx] = token_idx  # ()

    token_index = torch.arange(n_tokens, dtype=torch.int64)  # (l,)
    residue_index = torch.arange(n_tokens, dtype=torch.int64)  # (l,)
    asym_id = torch.zeros(n_tokens, dtype=torch.int64)  # (l,)
    sym_id = torch.zeros(n_tokens, dtype=torch.int64)  # (l,)
    entity_id = torch.ones(n_tokens, dtype=torch.int64)  # (l,)
    mol_type = torch.full(
        (n_tokens,), MOL_TYPE_PROTEIN, dtype=torch.int64
    )  # (l,)
    res_type = torch.tensor(res_type_vals, dtype=torch.int64)  # (l,)
    input_ids = torch.tensor(input_id_vals, dtype=torch.int64)  # (l,)
    token_bonds = torch.zeros(
        n_tokens, n_tokens, 1, dtype=torch.float32
    )  # (l, l, 1)
    token_attention_mask = torch.ones(n_tokens, dtype=torch.bool)  # (l,)
    distogram_atom_idx = torch.tensor(
        distogram_rep_atom_idx, dtype=torch.int64
    )  # (l,)

    msa = res_type.unsqueeze(0)  # (1, l), single-sequence MSA
    msa_attention_mask = torch.ones(1, n_tokens, dtype=torch.bool)  # (1, l)
    has_deletion = torch.zeros(1, n_tokens, dtype=torch.bool)  # (1, l)
    deletion_value = torch.zeros(1, n_tokens, dtype=torch.float32)  # (1, l)
    deletion_mean = torch.zeros(n_tokens, dtype=torch.float32)  # (l,)

    features: dict[str, Tensor] = {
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
    return {
        name: tensor.unsqueeze(0) for name, tensor in features.items()
    }  # each tensor gains a leading batch dimension b=1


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


def output_to_pdb(output: dict[str, Tensor]) -> str:
    """Render a protein-only ESMFold2 output dict as a PDB string."""
    try:
        from transformers.models.esm.openfold_utils import OFProtein, to_pdb
        from transformers.models.esm.openfold_utils import residue_constants as rc
    except ImportError as exc:
        raise ImportError(
            "PDB rendering requires a Transformers installation with "
            "transformers.models.esm.openfold_utils available."
        ) from exc

    coords = output["sample_atom_coords"]  # (b, s, a, 3) or (b_s, a, 3)
    if coords.dim() == 4:
        coords = coords[:, 0]  # (b, a, 3)
    coords_np = coords.detach().cpu().numpy()[0]  # (a, 3)

    plddt = output["plddt"].detach().cpu().numpy()[0]  # (l,)
    atom_to_token = output["atom_to_token"].detach().cpu().numpy()  # (b, a)
    ref_chars = output["ref_atom_name_chars"].detach().cpu().numpy()  # (b, a, 4)
    res_type = output["res_type"].detach().cpu().numpy()  # (b, l)
    token_mask = (
        output["token_attention_mask"].detach().cpu().numpy().astype(bool)
    )  # (b, l)
    atom_mask_in = (
        output["atom_attention_mask"].detach().cpu().numpy().astype(bool)
    )  # (b, a)
    residue_index_arr = output["residue_index"].detach().cpu().numpy()  # (b, l)

    if atom_to_token.ndim == 2:
        atom_to_token = atom_to_token[0]  # (a,)
        ref_chars = ref_chars[0]  # (a, 4)
        res_type = res_type[0]  # (l,)
        token_mask = token_mask[0]  # (l,)
        atom_mask_in = atom_mask_in[0]  # (a,)
        residue_index_arr = residue_index_arr[0]  # (l,)

    valid_tokens = np.where(token_mask)[0]  # (r,)
    n_res = valid_tokens.shape[0]

    aatype = np.full(
        n_res, rc.restype_order_with_x["X"], dtype=np.int64
    )  # (r,)
    for output_idx, token_idx in enumerate(valid_tokens):
        three_letter = _RES_TYPE_TO_3LETTER.get(int(res_type[token_idx]))
        if three_letter is not None and three_letter != "UNK":
            one_letter = rc.restype_3to1.get(three_letter, "X")
            aatype[output_idx] = rc.restype_order_with_x[one_letter]  # ()

    atom_positions = np.zeros((n_res, 37, 3), dtype=np.float32)  # (r, 37, 3)
    atom_mask = np.zeros((n_res, 37), dtype=np.float32)  # (r, 37)
    b_factors = np.zeros((n_res, 37), dtype=np.float32)  # (r, 37)
    token_to_output_idx = {
        int(token_idx): output_idx
        for output_idx, token_idx in enumerate(valid_tokens)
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
        atom_positions[output_idx, atom37_idx] = coords_np[atom_idx]  # (3,)
        atom_mask[output_idx, atom37_idx] = 1.0  # ()
        b_factors[output_idx, atom37_idx] = float(plddt[token_idx])  # ()

    protein = OFProtein(
        aatype=aatype,
        atom_positions=atom_positions,
        atom_mask=atom_mask,
        residue_index=residue_index_arr[valid_tokens].astype(np.int32) + 1,
        b_factors=b_factors,
    )
    return to_pdb(protein)

