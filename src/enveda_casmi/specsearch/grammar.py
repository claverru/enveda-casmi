from collections import Counter
from contextlib import suppress

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from enveda_casmi.chemistry import canonical_tautomer, molecule_key
from enveda_casmi.inference.plausibility import implausible

RDLogger.DisableLog("rdApp.*")

PEROXIDE_ALLENE_KETENE = tuple(
    Chem.MolFromSmarts(p)
    for p in (
        "[#8]-[#8]",
        "[#6]=[#6]=[#6]",
        "[#6]=[#6]=[#8]",
        "[#6]=[#6]=[#16]",
        "[#6]=[#6]=[#7]",
        "[#7]=[#7]=[#7]",
    )
)

PAT_DEACETYL = Chem.MolFromSmarts("[#7,#8][CX3](=[OX1])[CH3]")
PAT_DEMETHOXY = (
    Chem.MolFromSmarts("[#6][OX2][CH3]"),
    Chem.MolFromSmarts("[#6][CH2][OX2H1]"),
)

FORMULA_DELTAS: dict[str, tuple[int, ...]] = {
    "+O": (0, 0, 0, 1, 0, 0, 0, 0, 0, 0),
    "-O": (0, 0, 0, -1, 0, 0, 0, 0, 0, 0),
    "+CH2": (2, 1, 0, 0, 0, 0, 0, 0, 0, 0),
    "-CH2": (-2, -1, 0, 0, 0, 0, 0, 0, 0, 0),
    "+2H": (2, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    "-2H": (-2, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    "+H2O": (2, 0, 0, 1, 0, 0, 0, 0, 0, 0),
    "-H2O": (-2, 0, 0, -1, 0, 0, 0, 0, 0, 0),
    "+Ac": (2, 2, 0, 1, 0, 0, 0, 0, 0, 0),
    "-Ac": (-2, -2, 0, -1, 0, 0, 0, 0, 0, 0),
    "+OMe": (2, 1, 0, 1, 0, 0, 0, 0, 0, 0),
    "-OMe": (-2, -1, 0, -1, 0, 0, 0, 0, 0, 0),
    "+HO-Cl": (1, 0, 0, 1, 0, 0, 0, -1, 0, 0),
    "-HO+Cl": (-1, 0, 0, -1, 0, 0, 0, 1, 0, 0),
}


def ring_profile(mol: Chem.Mol) -> tuple[Counter[int], int]:
    info = mol.GetRingInfo()
    rings = [set(r) for r in info.AtomRings()]
    sizes = Counter(len(r) for r in rings)
    bridged = 0
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if len(rings[i] & rings[j]) >= 3:
                bridged += 1
    return sizes, bridged


def has_bredt_violation(mol: Chem.Mol) -> bool:
    info = mol.GetRingInfo()
    rings = [set(r) for r in info.AtomRings()]
    if len(rings) < 2:
        return False
    bridgeheads: set[int] = set()
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            shared = rings[i] & rings[j]
            if len(shared) >= 3 and (len(rings[i]) <= 7 or len(rings[j]) <= 7):
                only_i = rings[i] - shared
                only_j = rings[j] - shared
                for a in shared:
                    nbrs = {nb.GetIdx() for nb in mol.GetAtomWithIdx(a).GetNeighbors()}
                    if (nbrs & only_i) and (nbrs & only_j):
                        bridgeheads.add(a)
    if not bridgeheads:
        return False
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.IsInRing():
            u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if u in bridgeheads or v in bridgeheads:
                return True
    return False


def passes_mcb_guard(
    mol: Chem.Mol,
    seed_sizes: Counter[int],
    seed_bridged: int,
    check_rings: bool = True,
) -> bool:
    if any(mol.HasSubstructMatch(p) for p in PEROXIDE_ALLENE_KETENE):
        return False
    if implausible(mol):
        return False
    if has_bredt_violation(mol):
        return False
    if not check_rings:
        return True
    sizes, bridged = ring_profile(mol)
    if bridged > seed_bridged:
        return False
    for sz, cnt in sizes.items():
        if (sz in (3, 4) or sz >= 7) and cnt > seed_sizes.get(sz, 0):
            return False
    return True


def _clear_explicit_h(mol: Chem.Mol) -> None:
    for atom in mol.GetAtoms():
        if atom.GetNoImplicit():
            atom.SetNoImplicit(False)
            if not (
                atom.GetIsAromatic()
                and atom.GetAtomicNum() in (7, 15, 16)
                and atom.GetNumExplicitHs() > 0
            ):
                atom.SetNumExplicitHs(0)


def finalize_edit(
    rw: Chem.RWMol,
    target_formula: str,
    seed_sizes: Counter[int],
    seed_bridged: int,
    check_rings: bool = True,
    seen: dict | set | None = None,
) -> tuple[str, Chem.Mol] | None:
    try:
        mol = rw.GetMol()
        Chem.SanitizeMol(mol)
        _clear_explicit_h(mol)
        mol.UpdatePropertyCache(strict=True)
        Chem.RemoveStereochemistry(mol)
        if rdMolDescriptors.CalcMolFormula(mol) != target_formula:
            return None
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if "." in smi:
            return None
        if seen is not None and smi in seen:
            return None
        if not passes_mcb_guard(mol, seed_sizes, seed_bridged, check_rings=check_rings):
            return None
        return smi, mol
    except (ValueError, RuntimeError):
        return None


def prepare_kekule(
    smiles: str,
) -> tuple[Chem.Mol, Chem.Mol, set[int], str, list[int], Counter[int], int] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() < 3:
        return None
    Chem.RemoveStereochemistry(mol)
    mf = rdMolDescriptors.CalcMolFormula(mol)
    sizes, bridged = ring_profile(mol)
    orbits = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    arom_bonds = {b.GetIdx() for b in mol.GetBonds() if b.GetIsAromatic()}
    work = Chem.Mol(mol)
    try:
        Chem.Kekulize(work, clearAromaticFlags=True)
    except (ValueError, RuntimeError):
        return None
    for atom in work.GetAtoms():
        atom.SetNumExplicitHs(atom.GetTotalNumHs())
        atom.SetNoImplicit(True)
    return work, mol, arom_bonds, mf, orbits, sizes, bridged


def _set_h(em: Chem.RWMol, idx: int, h_val: int) -> bool:
    if h_val < 0:
        return False
    at = em.GetAtomWithIdx(idx)
    at.SetNoImplicit(True)
    at.SetNumExplicitHs(h_val)
    return True


def op_bond_order_shifts(
    work: Chem.Mol,
    arom_mol: Chem.Mol,
    target_formula: str,
    orbits: list[int],
    seed_sizes: Counter[int],
    seed_bridged: int,
    max_edits: int = 80,
    return_mols: bool = False,
) -> list:
    results: dict[str, tuple[str, Chem.Mol]] = {}
    n_atoms = work.GetNumAtoms()
    h_counts = [work.GetAtomWithIdx(i).GetTotalNumHs() for i in range(n_atoms)]
    z_nums = [work.GetAtomWithIdx(i).GetAtomicNum() for i in range(n_atoms)]

    double_bonds: list[tuple[int, int]] = []
    seen_db_orb: set[tuple[int, int]] = set()

    for bond in work.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            ok_pair = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
            if ok_pair not in seen_db_orb:
                seen_db_orb.add(ok_pair)
                double_bonds.append((u, v))

    def pack() -> list:
        if return_mols:
            return [(s, v[0], v[1]) for s, v in results.items()]
        return [(s, v[0]) for s, v in results.items()]

    def add_res(em: Chem.RWMol, subop: str) -> bool:
        out = finalize_edit(
            em, target_formula, seed_sizes, seed_bridged, check_rings=False, seen=results
        )
        if out is not None:
            results[out[0]] = (subop, out[1])
            return len(results) >= max_edits
        return False

    for u, v in double_bonds:
        for a, b in ((u, v), (v, u)):
            for nb in work.GetAtomWithIdx(b).GetNeighbors():
                w = nb.GetIdx()
                if w == a or h_counts[w] < 1 or z_nums[w] not in (6, 7, 8):
                    continue
                if work.GetBondBetweenAtoms(b, w).GetBondType() != Chem.BondType.SINGLE:
                    continue
                em = Chem.RWMol(work)
                em.GetBondBetweenAtoms(a, b).SetBondType(Chem.BondType.SINGLE)
                em.GetBondBetweenAtoms(b, w).SetBondType(Chem.BondType.DOUBLE)
                _set_h(em, a, h_counts[a] + 1)
                _set_h(em, w, h_counts[w] - 1)
                if add_res(em, "bo_allyl"):
                    return pack()

    seen_vin: set[tuple[int, int, int, int, int]] = set()
    for u, v in double_bonds:
        for a0, a1 in ((u, v), (v, u)):
            if z_nums[a0] not in (6, 7, 8):
                continue
            for nb1 in work.GetAtomWithIdx(a1).GetNeighbors():
                a2 = nb1.GetIdx()
                if a2 == a0:
                    continue
                if work.GetBondBetweenAtoms(a1, a2).GetBondType() != Chem.BondType.SINGLE:
                    continue
                for nb2 in work.GetAtomWithIdx(a2).GetNeighbors():
                    a3 = nb2.GetIdx()
                    if a3 in (a0, a1):
                        continue
                    if work.GetBondBetweenAtoms(a2, a3).GetBondType() != Chem.BondType.DOUBLE:
                        continue
                    for nb3 in work.GetAtomWithIdx(a3).GetNeighbors():
                        a4 = nb3.GetIdx()
                        if a4 in (a0, a1, a2) or h_counts[a4] < 1 or z_nums[a4] not in (6, 7, 8):
                            continue
                        if work.GetBondBetweenAtoms(a3, a4).GetBondType() != Chem.BondType.SINGLE:
                            continue
                        vk = (orbits[a0], orbits[a1], orbits[a2], orbits[a3], orbits[a4])
                        if vk in seen_vin:
                            continue
                        seen_vin.add(vk)
                        em = Chem.RWMol(work)
                        em.GetBondBetweenAtoms(a0, a1).SetBondType(Chem.BondType.SINGLE)
                        em.GetBondBetweenAtoms(a1, a2).SetBondType(Chem.BondType.DOUBLE)
                        em.GetBondBetweenAtoms(a2, a3).SetBondType(Chem.BondType.SINGLE)
                        em.GetBondBetweenAtoms(a3, a4).SetBondType(Chem.BondType.DOUBLE)
                        _set_h(em, a0, h_counts[a0] + 1)
                        _set_h(em, a4, h_counts[a4] - 1)
                        if add_res(em, "bo_vinylogous"):
                            return pack()

    for c_atom in work.GetAtoms():
        if c_atom.GetAtomicNum() != 6:
            continue
        c_idx = c_atom.GetIdx()
        o_dbl = None
        x_single = []
        r_nbrs = []
        for nb in c_atom.GetNeighbors():
            ni = nb.GetIdx()
            bt = work.GetBondBetweenAtoms(c_idx, ni).GetBondType()
            if bt == Chem.BondType.DOUBLE and nb.GetAtomicNum() == 8 and nb.GetDegree() == 1:
                o_dbl = ni
            elif bt == Chem.BondType.SINGLE:
                if nb.GetAtomicNum() in (7, 8) and nb.GetDegree() == 2:
                    x_single.append(ni)
                else:
                    r_nbrs.append(ni)
        if o_dbl is not None and len(x_single) == 1 and len(r_nbrs) == 1:
            x_idx = x_single[0]
            r1 = r_nbrs[0]
            x_other = [n.GetIdx() for n in work.GetAtomWithIdx(x_idx).GetNeighbors() if n.GetIdx() != c_idx]
            if len(x_other) == 1:
                r2 = x_other[0]
                if (
                    r1 != r2
                    and work.GetBondBetweenAtoms(x_idx, r2).GetBondType() == Chem.BondType.SINGLE
                    and work.GetBondBetweenAtoms(r1, x_idx) is None
                    and work.GetBondBetweenAtoms(r2, c_idx) is None
                ):
                    em = Chem.RWMol(work)
                    em.RemoveBond(r1, c_idx)
                    em.RemoveBond(r2, x_idx)
                    em.AddBond(r1, x_idx, Chem.BondType.SINGLE)
                    em.AddBond(r2, c_idx, Chem.BondType.SINGLE)
                    if add_res(em, "ester_flip"):
                        return pack()

    seen_ome: set[int] = set()
    for o_atom in work.GetAtoms():
        if o_atom.GetAtomicNum() != 8 or o_atom.GetDegree() != 2:
            continue
        o_idx = o_atom.GetIdx()
        if orbits[o_idx] in seen_ome:
            continue
        nbs = [n.GetIdx() for n in o_atom.GetNeighbors()]
        for me_idx, anc_idx in ((nbs[0], nbs[1]), (nbs[1], nbs[0])):
            me = work.GetAtomWithIdx(me_idx)
            if me.GetAtomicNum() == 6 and me.GetDegree() == 1 and h_counts[me_idx] == 3:
                seen_ome.add(orbits[o_idx])
                em = Chem.RWMol(work)
                em.RemoveBond(anc_idx, o_idx)
                em.AddBond(anc_idx, me_idx, Chem.BondType.SINGLE)
                _set_h(em, me_idx, 2)
                _set_h(em, o_idx, 1)
                if add_res(em, "ome_ch2oh"):
                    return pack()
                break

    seen_ch2oh: set[int] = set()
    for c_atom in work.GetAtoms():
        if c_atom.GetAtomicNum() != 6 or c_atom.GetDegree() != 2 or h_counts[c_atom.GetIdx()] != 2:
            continue
        c_idx = c_atom.GetIdx()
        if orbits[c_idx] in seen_ch2oh:
            continue
        nbs = [n.GetIdx() for n in c_atom.GetNeighbors()]
        for oh_idx, anc_idx in ((nbs[0], nbs[1]), (nbs[1], nbs[0])):
            oh = work.GetAtomWithIdx(oh_idx)
            if oh.GetAtomicNum() == 8 and oh.GetDegree() == 1 and h_counts[oh_idx] == 1:
                seen_ch2oh.add(orbits[c_idx])
                em = Chem.RWMol(work)
                em.RemoveBond(anc_idx, c_idx)
                em.AddBond(anc_idx, oh_idx, Chem.BondType.SINGLE)
                _set_h(em, c_idx, 3)
                _set_h(em, oh_idx, 0)
                if add_res(em, "ch2oh_ome"):
                    return pack()
                break

    seen_het: set[tuple[int, int]] = set()
    for het_atom in work.GetAtoms():
        het = het_atom.GetIdx()
        if z_nums[het] != 8 or not het_atom.IsInRing() or het_atom.GetDegree() != 2:
            continue
        for ring in work.GetRingInfo().AtomRings():
            if het not in ring:
                continue
            for tgt in ring:
                if tgt == het or z_nums[tgt] != 6:
                    continue
                if h_counts[tgt] != 2 or work.GetAtomWithIdx(tgt).GetDegree() != 2:
                    continue
                k = (orbits[het], orbits[tgt])
                if k in seen_het:
                    continue
                seen_het.add(k)
                em = Chem.RWMol(work)
                em.GetAtomWithIdx(het).SetAtomicNum(6)
                _set_h(em, het, 2)
                em.GetAtomWithIdx(tgt).SetAtomicNum(8)
                _set_h(em, tgt, 0)
                if add_res(em, "ring_het_walk"):
                    return pack()

    return pack()


def op_bridge_and_pendant(
    work: Chem.Mol,
    target_formula: str,
    orbits: list[int],
    seed_sizes: Counter[int],
    seed_bridged: int,
    max_pendant: int = 12,
    max_edits: int = 64,
    atom_priority: list[float] | None = None,
    return_mols: bool = False,
    arom_mol: Chem.Mol | None = None,
) -> list:
    if max_edits <= 0:
        return []
    cap_mig, cap_co, cap_swap, cap_bridge = 36, 8, 4, 16
    results: dict[str, tuple[str, Chem.Mol]] = {}
    n_atoms = work.GetNumAtoms()
    h_counts = [work.GetAtomWithIdx(i).GetTotalNumHs() for i in range(n_atoms)]
    z_nums = [work.GetAtomWithIdx(i).GetAtomicNum() for i in range(n_atoms)]
    arom_n_tertiary: set[int] = set()
    if arom_mol is not None:
        arom_n_tertiary = {
            a.GetIdx()
            for a in arom_mol.GetAtoms()
            if a.GetIsAromatic() and a.GetAtomicNum() == 7 and a.GetTotalNumHs() == 0
        }

    adj: list[list[tuple[int, Chem.BondType]]] = [[] for _ in range(n_atoms)]
    for bond in work.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        adj[u].append((v, bt))
        adj[v].append((u, bt))

    def split_bridge(u: int, v: int) -> tuple[set[int], set[int]]:
        comp_u: set[int] = {u}
        stack = [u]
        while stack:
            cur = stack.pop()
            for nb, _ in adj[cur]:
                if (cur == u and nb == v) or (cur == v and nb == u):
                    continue
                if nb not in comp_u:
                    comp_u.add(nb)
                    stack.append(nb)
        return comp_u, set(range(n_atoms)) - comp_u

    pendants: list[tuple[int, int, set[int]]] = []
    block_bridges: list[tuple[int, int, set[int], set[int]]] = []
    seen_p_orb: set[tuple[int, int]] = set()

    for bond in work.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        comp_u, comp_v = split_bridge(u, v)
        if len(comp_u) < len(comp_v):
            small, big, s_att, b_anc = comp_u, comp_v, u, v
        else:
            small, big, s_att, b_anc = comp_v, comp_u, v, u
        key = (orbits[b_anc], orbits[s_att])
        if 1 <= len(small) <= max_pendant and key not in seen_p_orb:
            seen_p_orb.add(key)
            pendants.append((b_anc, s_att, small))
        if len(small) >= 5 and len(big) >= 5:
            block_bridges.append((b_anc, s_att, big, small))

    if atom_priority is not None:
        pendants.sort(key=lambda x: -atom_priority[x[0]])

    def pack() -> list:
        if return_mols:
            return [(s, v[0], v[1]) for s, v in results.items()]
        return [(s, v[0]) for s, v in results.items()]

    sub_counts: dict[str, int] = {}

    def add_res(em: Chem.RWMol, subop: str, cap: int) -> tuple[bool, bool]:
        out = finalize_edit(
            em, target_formula, seed_sizes, seed_bridged, check_rings=False, seen=results
        )
        if out is not None:
            results[out[0]] = (subop, out[1])
            sub_counts[subop] = sub_counts.get(subop, 0) + 1
            return sub_counts[subop] >= cap, len(results) >= max_edits
        return False, False

    cand_sites = list(range(n_atoms))
    if atom_priority is not None:
        cand_sites.sort(key=lambda i: -atom_priority[i])

    stop_sub = cap_mig <= 0
    for b_anc, s_att, small in pendants:
        if stop_sub:
            break
        if b_anc in arom_n_tertiary:
            continue
        seen_tgt_orb: set[int] = set()
        for tgt in cand_sites:
            if tgt in small or tgt == b_anc or h_counts[tgt] < 1:
                continue
            if z_nums[tgt] not in (6, 7, 8):
                continue
            if orbits[tgt] in seen_tgt_orb:
                continue
            seen_tgt_orb.add(orbits[tgt])
            em = Chem.RWMol(work)
            em.RemoveBond(b_anc, s_att)
            em.AddBond(tgt, s_att, Chem.BondType.SINGLE)
            _set_h(em, b_anc, h_counts[b_anc] + 1)
            _set_h(em, tgt, h_counts[tgt] - 1)
            hit_cap, hit_tot = add_res(em, "pendant_mig", cap_mig)
            if hit_tot:
                return pack()
            if hit_cap:
                stop_sub = True
                break

    seen_co: set[int] = set()
    stop_sub = cap_co <= 0
    for bond in work.GetBonds():
        if stop_sub:
            break
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for o_idx, c_idx in ((u, v), (v, u)):
            if stop_sub:
                break
            if z_nums[o_idx] == 8 and work.GetAtomWithIdx(o_idx).GetDegree() == 1 and z_nums[c_idx] == 6:
                if orbits[c_idx] in seen_co:
                    continue
                seen_co.add(orbits[c_idx])
                seen_tgt_orb = set()
                for tgt in cand_sites:
                    if tgt in (o_idx, c_idx) or z_nums[tgt] != 6 or h_counts[tgt] < 2:
                        continue
                    if orbits[tgt] in seen_tgt_orb:
                        continue
                    seen_tgt_orb.add(orbits[tgt])
                    em = Chem.RWMol(work)
                    em.RemoveBond(c_idx, o_idx)
                    em.AddBond(tgt, o_idx, Chem.BondType.DOUBLE)
                    _set_h(em, c_idx, h_counts[c_idx] + 2)
                    _set_h(em, tgt, h_counts[tgt] - 2)
                    hit_cap, hit_tot = add_res(em, "carbonyl_mig", cap_co)
                    if hit_tot:
                        return pack()
                    if hit_cap:
                        stop_sub = True
                        break

    seen_sw: set[tuple[int, int, int, int]] = set()
    stop_sub = cap_swap <= 0
    for i in range(len(pendants)):
        if stop_sub:
            break
        anc1, att1, sm1 = pendants[i]
        for j in range(i + 1, len(pendants)):
            anc2, att2, sm2 = pendants[j]
            if anc1 == anc2 or anc1 in sm2 or anc2 in sm1 or (sm1 & sm2):
                continue
            k = (orbits[anc1], orbits[att1], orbits[anc2], orbits[att2])
            if k in seen_sw:
                continue
            seen_sw.add(k)
            em = Chem.RWMol(work)
            em.RemoveBond(anc1, att1)
            em.RemoveBond(anc2, att2)
            em.AddBond(anc1, att2, Chem.BondType.SINGLE)
            em.AddBond(anc2, att1, Chem.BondType.SINGLE)
            hit_cap, hit_tot = add_res(em, "pendant_swap", cap_swap)
            if hit_tot:
                return pack()
            if hit_cap:
                stop_sub = True
                break

    stop_sub = cap_bridge <= 0
    for b_anc, s_att, big, small in block_bridges:
        if stop_sub:
            break
        for anc, att, host in ((b_anc, s_att, big), (s_att, b_anc, small)):
            if stop_sub:
                break
            if anc in arom_n_tertiary:
                continue
            seen_tgt = set()
            for tgt in host:
                if tgt == anc or h_counts[tgt] < 1 or z_nums[tgt] not in (6, 7):
                    continue
                if orbits[tgt] in seen_tgt:
                    continue
                seen_tgt.add(orbits[tgt])
                em = Chem.RWMol(work)
                em.RemoveBond(anc, att)
                em.AddBond(tgt, att, Chem.BondType.SINGLE)
                _set_h(em, anc, h_counts[anc] + 1)
                _set_h(em, tgt, h_counts[tgt] - 1)
                hit_cap, hit_tot = add_res(em, "bridge_reattach", cap_bridge)
                if hit_tot:
                    return pack()
                if hit_cap:
                    stop_sub = True
                    break

    return pack()


_FRAG_CACHE: dict[str, Chem.Mol | None] = {}


def _add_fragment_at(
    work: Chem.Mol,
    attach_idx: int,
    h_attach: int,
    frag_smiles: str,
    frag_attach_atom: int = 0,
) -> Chem.RWMol | None:
    if frag_smiles not in _FRAG_CACHE:
        _FRAG_CACHE[frag_smiles] = Chem.MolFromSmiles(frag_smiles)
    frag = _FRAG_CACHE[frag_smiles]
    if frag is None or h_attach < 1:
        return None
    fh = frag.GetAtomWithIdx(frag_attach_atom).GetTotalNumHs()
    if fh < 1:
        return None
    n0 = work.GetNumAtoms()
    comb = Chem.CombineMols(work, frag)
    em = Chem.RWMol(comb)
    f_idx = n0 + frag_attach_atom
    em.AddBond(attach_idx, f_idx, Chem.BondType.SINGLE)
    _set_h(em, attach_idx, h_attach - 1)
    _set_h(em, f_idx, fh - 1)
    return em


def _remove_atoms_and_add_h(work: Chem.Mol, drop: set[int], anchor: int, add_h: int) -> Chem.RWMol:
    em = Chem.RWMol(work)
    _set_h(em, anchor, work.GetAtomWithIdx(anchor).GetTotalNumHs() + add_h)
    for idx in sorted(drop, reverse=True):
        em.RemoveAtom(idx)
    return em


def op_formula_delta_complete(
    work: Chem.Mol,
    arom_bonds: set[int],
    delta_name: str,
    target_formula: str,
    orbits: list[int],
    seed_sizes: Counter[int],
    seed_bridged: int,
    max_edits: int = 80,
    return_mols: bool = False,
) -> list:
    results: dict[str, tuple[str, Chem.Mol]] = {}
    n_atoms = work.GetNumAtoms()
    h_counts = [work.GetAtomWithIdx(i).GetTotalNumHs() for i in range(n_atoms)]
    z_nums = [work.GetAtomWithIdx(i).GetAtomicNum() for i in range(n_atoms)]

    def pack() -> list:
        if return_mols:
            return [(s, v[0], v[1]) for s, v in results.items()]
        return [(s, v[0]) for s, v in results.items()]

    def add_res(em: Chem.RWMol | None, check_rings: bool = True) -> bool:
        if em is None:
            return False
        out = finalize_edit(
            em, target_formula, seed_sizes, seed_bridged, check_rings=check_rings, seen=results
        )
        if out is not None:
            results[out[0]] = (f"delta_{delta_name}", out[1])
            return len(results) >= max_edits
        return False

    seen_orb: set[int] = set()

    if delta_name == "+O":
        for i in range(n_atoms):
            if z_nums[i] not in (6, 7) or h_counts[i] < 1 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            if add_res(_add_fragment_at(work, i, h_counts[i], "O"), check_rings=False):
                return pack()
        seen_b: set[tuple[int, int]] = set()
        for b in work.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
                continue
            if z_nums[u] != 6 or z_nums[v] != 6:
                continue
            k = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
            if k in seen_b:
                continue
            seen_b.add(k)
            em = Chem.RWMol(work)
            em.RemoveBond(u, v)
            oi = em.AddAtom(Chem.Atom(8))
            em.AddBond(u, oi, Chem.BondType.SINGLE)
            em.AddBond(oi, v, Chem.BondType.SINGLE)
            if add_res(em, check_rings=False):
                return pack()
        seen_ep: set[tuple[int, int]] = set()
        for b in work.GetBonds():
            if b.GetIdx() in arom_bonds or b.GetBondType() != Chem.BondType.DOUBLE:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if z_nums[u] != 6 or z_nums[v] != 6:
                continue
            k = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
            if k in seen_ep:
                continue
            seen_ep.add(k)
            em = Chem.RWMol(work)
            em.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
            oi = em.AddAtom(Chem.Atom(8))
            em.AddBond(u, oi, Chem.BondType.SINGLE)
            em.AddBond(v, oi, Chem.BondType.SINGLE)
            if add_res(em, check_rings=False):
                return pack()

    elif delta_name == "-O":
        for i in range(n_atoms):
            if z_nums[i] != 8 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            a = work.GetAtomWithIdx(i)
            if (
                a.GetDegree() == 1
                and h_counts[i] == 1
                and work.GetBondBetweenAtoms(i, a.GetNeighbors()[0].GetIdx()).GetBondType()
                == Chem.BondType.SINGLE
            ):
                anc = a.GetNeighbors()[0].GetIdx()
                if add_res(_remove_atoms_and_add_h(work, {i}, anc, 1), check_rings=False):
                    return pack()
            elif a.GetDegree() == 2 and not a.IsInRing():
                u, v = [n.GetIdx() for n in a.GetNeighbors()]
                if work.GetBondBetweenAtoms(u, v) is None:
                    em = Chem.RWMol(work)
                    em.AddBond(u, v, Chem.BondType.SINGLE)
                    em.RemoveAtom(i)
                    if add_res(em, check_rings=True):
                        return pack()

    elif delta_name == "+CH2":
        for i in range(n_atoms):
            if z_nums[i] not in (6, 7, 8) or h_counts[i] < 1 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            if add_res(_add_fragment_at(work, i, h_counts[i], "C"), check_rings=False):
                return pack()
        seen_b = set()
        for b in work.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            k = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
            if k in seen_b:
                continue
            seen_b.add(k)
            em = Chem.RWMol(work)
            em.RemoveBond(u, v)
            ci = em.AddAtom(Chem.Atom(6))
            em.AddBond(u, ci, Chem.BondType.SINGLE)
            em.AddBond(ci, v, Chem.BondType.SINGLE)
            if add_res(em, check_rings=False):
                return pack()

    elif delta_name == "-CH2":
        for i in range(n_atoms):
            if z_nums[i] != 6 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            a = work.GetAtomWithIdx(i)
            if a.GetDegree() == 1 and h_counts[i] == 3:
                anc = a.GetNeighbors()[0].GetIdx()
                if add_res(_remove_atoms_and_add_h(work, {i}, anc, 1), check_rings=False):
                    return pack()
            elif a.GetDegree() == 2 and h_counts[i] == 2 and not a.IsInRing():
                u, v = [n.GetIdx() for n in a.GetNeighbors()]
                if work.GetBondBetweenAtoms(u, v) is None:
                    em = Chem.RWMol(work)
                    em.AddBond(u, v, Chem.BondType.SINGLE)
                    em.RemoveAtom(i)
                    if add_res(em, check_rings=True):
                        return pack()

    elif delta_name == "+2H":
        seen_b = set()
        for b in work.GetBonds():
            if b.GetBondType() != Chem.BondType.DOUBLE:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            k = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
            if k in seen_b:
                continue
            seen_b.add(k)
            em = Chem.RWMol(work)
            em.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
            _set_h(em, u, h_counts[u] + 1)
            _set_h(em, v, h_counts[v] + 1)
            if add_res(em, check_rings=False):
                return pack()

    elif delta_name == "-2H":
        seen_b = set()
        for b in work.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if (
                h_counts[u] < 1
                or h_counts[v] < 1
                or z_nums[u] not in (6, 7, 8)
                or z_nums[v] not in (6, 7, 8)
            ):
                continue
            k = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
            if k in seen_b:
                continue
            seen_b.add(k)
            em = Chem.RWMol(work)
            em.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.DOUBLE)
            _set_h(em, u, h_counts[u] - 1)
            _set_h(em, v, h_counts[v] - 1)
            if add_res(em, check_rings=False):
                return pack()

    elif delta_name == "+H2O":
        seen_b = set()
        seen_ro: set[tuple[int, int]] = set()
        for b in work.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if b.GetBondType() == Chem.BondType.DOUBLE:
                k = (min(orbits[u], orbits[v]), max(orbits[u], orbits[v]))
                if k in seen_b:
                    continue
                seen_b.add(k)
                for a_h, a_oh in ((u, v), (v, u)):
                    if z_nums[a_oh] != 6:
                        continue
                    em = Chem.RWMol(work)
                    em.GetBondBetweenAtoms(u, v).SetBondType(Chem.BondType.SINGLE)
                    _set_h(em, a_h, h_counts[a_h] + 1)
                    oi = em.AddAtom(Chem.Atom(8))
                    em.AddBond(a_oh, oi, Chem.BondType.SINGLE)
                    _set_h(em, oi, 1)
                    if add_res(em, check_rings=False):
                        return pack()
            elif b.GetBondType() == Chem.BondType.SINGLE and b.IsInRing():
                for c_idx, o_idx in ((u, v), (v, u)):
                    if z_nums[c_idx] == 6 and z_nums[o_idx] == 8:
                        rk = (orbits[c_idx], orbits[o_idx])
                        if rk in seen_ro:
                            continue
                        seen_ro.add(rk)
                        em = Chem.RWMol(work)
                        em.RemoveBond(c_idx, o_idx)
                        _set_h(em, o_idx, h_counts[o_idx] + 1)
                        oi = em.AddAtom(Chem.Atom(8))
                        em.AddBond(c_idx, oi, Chem.BondType.SINGLE)
                        _set_h(em, oi, 1)
                        if add_res(em, check_rings=False):
                            return pack()

    elif delta_name == "-H2O":
        seen_b = set()
        for i in range(n_atoms):
            if z_nums[i] != 8 or work.GetAtomWithIdx(i).GetDegree() != 1 or h_counts[i] != 1:
                continue
            c1 = work.GetAtomWithIdx(i).GetNeighbors()[0].GetIdx()
            if z_nums[c1] != 6:
                continue
            for nb in work.GetAtomWithIdx(c1).GetNeighbors():
                c2 = nb.GetIdx()
                if (
                    c2 == i
                    or h_counts[c2] < 1
                    or work.GetBondBetweenAtoms(c1, c2).GetBondType() != Chem.BondType.SINGLE
                ):
                    continue
                k = (orbits[c1], orbits[c2])
                if k in seen_b:
                    continue
                seen_b.add(k)
                em = Chem.RWMol(work)
                em.GetBondBetweenAtoms(c1, c2).SetBondType(Chem.BondType.DOUBLE)
                _set_h(em, c2, h_counts[c2] - 1)
                em.RemoveAtom(i)
                if add_res(em, check_rings=False):
                    return pack()

    elif delta_name == "+Ac":
        for i in range(n_atoms):
            if z_nums[i] not in (7, 8) or h_counts[i] < 1 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            if add_res(_add_fragment_at(work, i, h_counts[i], "C(=O)C", 0), check_rings=False):
                return pack()

    elif delta_name == "-Ac":
        for anc, c_co, o_co, c_me in work.GetSubstructMatches(PAT_DEACETYL):
            if orbits[c_co] in seen_orb:
                continue
            seen_orb.add(orbits[c_co])
            if add_res(_remove_atoms_and_add_h(work, {c_co, o_co, c_me}, anc, 1), check_rings=False):
                return pack()

    elif delta_name == "+OMe":
        for i in range(n_atoms):
            if z_nums[i] != 6 or h_counts[i] < 1 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            if add_res(_add_fragment_at(work, i, h_counts[i], "OC", 0), check_rings=False):
                return pack()
            if add_res(_add_fragment_at(work, i, h_counts[i], "CO", 0), check_rings=False):
                return pack()

    elif delta_name == "-OMe":
        for pat in PAT_DEMETHOXY:
            for anc, a1, a2 in work.GetSubstructMatches(pat):
                if orbits[a1] in seen_orb:
                    continue
                seen_orb.add(orbits[a1])
                if add_res(_remove_atoms_and_add_h(work, {a1, a2}, anc, 1), check_rings=False):
                    return pack()

    elif delta_name == "+HO-Cl":
        for i in range(n_atoms):
            if z_nums[i] != 17 or orbits[i] in seen_orb:
                continue
            seen_orb.add(orbits[i])
            em = Chem.RWMol(work)
            em.GetAtomWithIdx(i).SetAtomicNum(8)
            _set_h(em, i, 1)
            if add_res(em, check_rings=False):
                return pack()

    elif delta_name == "-HO+Cl":
        for i in range(n_atoms):
            if (
                z_nums[i] != 8
                or work.GetAtomWithIdx(i).GetDegree() != 1
                or h_counts[i] != 1
                or orbits[i] in seen_orb
            ):
                continue
            seen_orb.add(orbits[i])
            em = Chem.RWMol(work)
            em.GetAtomWithIdx(i).SetAtomicNum(17)
            _set_h(em, i, 0)
            if add_res(em, check_rings=False):
                return pack()

    return pack()


def metric_and_ik14(smiles: str) -> tuple[str | None, str | None]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    Chem.RemoveStereochemistry(mol)
    raw = molecule_key(mol)
    taut = None
    with suppress(Exception):
        taut = canonical_tautomer(Chem.Mol(mol))
    mkey = (molecule_key(taut) if taut is not None else None) or raw
    return mkey, raw
