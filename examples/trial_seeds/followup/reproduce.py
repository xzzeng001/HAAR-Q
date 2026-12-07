"""Fixed-support Ritz and signed Dice warm-start controls for native HAAR-VMC."""
from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import struct
from time import perf_counter

import numpy as np
from pyscf import ao2mo, fci
from pyscf.tools import fcidump
import torch

from haar_q.algorithms.vmc import expand_seeds, _projected_energy_loss
from haar_q.models.fcidump import Model, ModelConfig, MlpConfig
from haar_q.utility.bitspack import pack_int
from haar_q.utility.losses import sum_filtered_angle_scaled_log

QASM_PIN = "d07c0bf05ed143997e6b5d62c999f798fad648b1"
HAAR_PIN = "491ee73d9278c5453d7929922a00ba7d9c3fc3fd"


def qasm_state(path, n=20):
    """Exact logical unitary replay; unsupported operations fail rather than silently skip."""
    idx = np.arange(1 << n, dtype=np.int32)
    psi = np.zeros(1 << n)
    psi[0] = 1.0
    counts = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(("OPENQASM", "include", "qreg", "//")):
            continue
        m = re.fullmatch(r"(x|h|ry|cx)(?:\(([^()]+)\))?\s+q\[(\d+)\](?:\s*,\s*q\[(\d+)\])?;", line)
        if m is None:
            raise ValueError(f"Unsupported QASM: {line}")
        gate, angle, a, b = m.groups()
        a = int(a)
        counts[gate] = counts.get(gate, 0) + 1
        if gate == "cx":
            b = int(b)
            psi = psi[idx ^ ((((idx >> a) & 1)) << b)]
        elif gate == "x":
            psi = psi[idx ^ (1 << a)]
        else:
            j = idx[(idx & (1 << a)) == 0]
            k = j | (1 << a)
            if gate == "h":
                c = s = np.sqrt(0.5)
                sign = -1.0
            else:
                c, s = np.cos(float(angle) / 2), np.sin(float(angle) / 2)
                sign = 1.0
            v, w = psi[j].copy(), psi[k].copy()
            psi[j], psi[k] = c * v - sign * s * w, s * v + sign * c * w
    assert abs(np.vdot(psi, psi) - 1.0) < 1e-11
    return psi, counts


def load_space(path):
    obj = fcidump.read(str(path), molpro_orbsym=False, verbose=False)
    n = int(obj["NORB"])
    assert (n, obj["NELEC"], obj["MS2"]) == (10, 10, 0)
    h1, eri, enuc = obj["H1"], ao2mo.restore(1, obj["H2"], n), obj["ECORE"]
    occs = fci.cistring.make_strings(range(n), 5)
    labels, signs = [], []
    for a in occs:
        for b in occs:
            x = sum(((int(a) >> j) & 1) << (2*j) | ((int(b) >> j) & 1) << (2*j+1)
                    for j in range(n))
            parity = sum((int(a) >> (j+1)).bit_count() for j in range(n) if (int(b) >> j) & 1)
            labels.append(x)
            signs.append((-1)**parity)
    labels, signs = np.array(labels), np.array(signs)
    h2eff = fci.direct_spin1.absorb_h1e(h1, eri, n, (5,5), .5)
    shape = (len(occs), len(occs))
    def H(v):
        v = v.reshape(-1)
        u = (v * signs).reshape(shape)
        if np.iscomplexobj(u):
            applied = (fci.direct_spin1.contract_2e(h2eff,u.real.copy(),n,(5,5)) +
                       1j*fci.direct_spin1.contract_2e(h2eff,u.imag.copy(),n,(5,5)))
        else:
            applied = fci.direct_spin1.contract_2e(h2eff,u,n,(5,5))
        return applied.reshape(-1) * signs + enuc * v
    calc = fci.direct_spin1.FCISolver()
    calc.conv_tol = 1e-12
    efci, cfci = calc.kernel(h1, eri, n, (5,5), ecore=enuc)
    assert calc.converged
    F = cfci.ravel()*signs
    assert np.linalg.norm(H(F) - efci*F) < 2e-6
    return n, labels, H, efci, F


def hci_rank_cap(H, hf, dim, k):
    """Deterministic variational heat-bath criterion, ranked one insertion at a time."""
    idx, columns = [hf], []
    for step in range(k):
        v = np.zeros(dim)
        v[idx[-1]] = 1.0
        columns.append(H(v))
        mat = np.column_stack(columns)
        energy, coeff = np.linalg.eigh(mat[idx])
        if step + 1 == k:
            break
        weight = np.max(abs(mat * coeff[:,0]), axis=1)
        weight[idx] = -1.
        winner = int(np.argmax(weight))
        assert weight[winner] > 0
        idx.append(winner)
    return np.array(idx), coeff[:,0], float(energy[0])


def as_label(packed):
    rows = packed.detach().cpu().numpy().astype(np.int64)
    return rows @ (1 << (8*np.arange(rows.shape[1])))


def metrics(v, H, E, F):
    v = np.asarray(v) / np.linalg.norm(v)
    hv = H(v)
    ev = float(np.vdot(v, hv).real)
    return {"energy_Eh": ev, "error_mEh": float(1000*(ev-E)),
            "variance_Eh2": float(np.vdot(hv-ev*v,hv-ev*v).real),
            "fci_fidelity": float(abs(np.vdot(F,v))**2)}


def one_arm(model, packs, labels, H, E, F, k, seed, warmup, steps, cycles, trial_index, coeff, support_details=False):
    torch.manual_seed(seed)
    net = MlpConfig(hidden=(32,)).create(model).to(dtype=torch.float64)
    config_to_i = {int(s): i for i,s in enumerate(labels)}

    def evaluate(ci=None):
        with torch.no_grad():
            full = torch.cat([net(batch) for batch in torch.split(packs,2048)]).numpy()
        m = metrics(full,H,E,F)
        if ci is not None and support_details:
            full = full / np.linalg.norm(full)
            inside = np.zeros_like(full)
            inside[ci] = full[ci]
            outside = full - inside
            m.update(support_q0_lsb=labels[ci].tolist(),
                support_mass=float(np.vdot(inside,inside).real),
                energy_components_Eref_Eh=[
                    float(np.vdot(inside,H(inside)-E*inside).real),
                    float(np.vdot(outside,H(outside)-E*outside).real),
                    float(2*np.vdot(inside,H(outside)).real)])
            assert abs(sum(m["energy_components_Eref_Eh"])-m["error_mEh"]/1000)<1e-9
        return m

    def native_energy(c):
        with torch.no_grad():
            v = net(c)
            hv = model.apply_within(c,v,c)
            return float((torch.vdot(v,hv)/torch.vdot(v,v)).real)

    wloss = None
    t0 = perf_counter()
    if coeff is not None:
        optim = torch.optim.Adam(net.parameters(), lr=.01)
        target = torch.tensor(coeff, dtype=torch.complex128)
        train = packs[trial_index]
        for _ in range(warmup):
            optim.zero_grad()
            loss = sum_filtered_angle_scaled_log(target, net(train))
            loss.backward()
            optim.step()
        wloss = float(loss.detach())
    tw = perf_counter()-t0
    start = evaluate()
    optim = torch.optim.Adam(net.parameters(), lr=.004)
    cycles_out = []
    torch.manual_seed(seed + 20000)
    for _ in range(cycles):
        t0 = perf_counter()
        seeds, amp, *_ = net.generate_unique(k)
        bases = torch.unique(expand_seeds(model,seeds,amp,64),dim=0)
        # Same objective and derivative implementation as VmcConfig.main.
        for j in range(steps):
            optim.zero_grad()
            v = net(bases)
            with torch.no_grad():
                hv = model.apply_within(bases,v,bases)
            _, loss = _projected_energy_loss(v,hv)
            loss.backward()
            optim.step()
        t1 = perf_counter()
        ci = np.array([config_to_i[x] for x in as_label(bases)])
        hcols = []
        for i in ci:
            u = np.zeros(len(labels))
            u[i] = 1.
            hcols.append(H(u)[ci])
        e_ritz = float(np.linalg.eigvalsh(np.column_stack(hcols))[0])
        with torch.no_grad():
            p = net(bases).numpy()
        v1 = float(np.vdot(p,np.column_stack(hcols)@p).real/np.vdot(p,p).real)
        v2 = native_energy(bases)
        assert abs(v1-v2) < 1e-9, (v1,v2)
        support = set(ci)
        overlap = sum(int(j) in support for j in trial_index)
        cycles_out.append({"sampled":len(seeds),"basis_size":len(bases),
                           "projected_Eh":v2,"ritz_Eh":e_ritz,
                           "training_manifold_over_ritz_mEh":1000*(v2-e_ritz),
                           "trial_labels_in_basis":overlap,"seconds":t1-t0,**evaluate(ci)})
    return {"seed":seed,"pretraining_last_loss":wloss,"pretraining_seconds":tw,
            "before_first_cycle":start,"cycles":cycles_out}


def ritz_on_labels(H, indices, dim):
    columns = []
    for i in indices:
        u = np.zeros(dim)
        u[i] = 1
        columns.append(H(u)[indices])
    h = np.column_stack(columns)
    np.testing.assert_allclose(h, h.T, atol=1e-10, rtol=0)
    E, C = np.linalg.eigh(h)
    return C[:, 0]

def read_signed_dice(path, labels, H):
    payload = path.read_bytes()
    count, n = struct.unpack_from("<ii", payload)
    assert n == 10 and 8 <= count <= len(labels)
    assert len(payload) == 8 + count * (8 + n)
    pos = {int(s): i for i, s in enumerate(labels)}
    idx, co = [], []
    for c, occ in struct.iter_unpack("<d10s", payload[8:]):
        a = [i for i, o in enumerate(occ) if o in b"a2"]
        b = [i for i, o in enumerate(occ) if o in b"b2"]
        assert len(a)==len(b)==5 and all(o in b"0ab2" for o in occ)
        sign = (-1)**sum(i>j for i in a for j in b)
        idx.append(pos[sum(1<<(2*i) for i in a)+sum(1<<(2*i+1) for i in b)])
        co.append(c*sign)
    idx, co = np.array(idx), np.array(co)
    assert len(set(idx)) == len(idx) and abs(np.linalg.norm(co)-1)<1e-8
    assert np.all(np.diff(abs(co))<=1e-13)
    v=np.zeros(len(labels))
    v[idx]=co
    evar, = struct.unpack("<d",path.with_name("shci.e").read_bytes())
    eh=float(v@H(v)/(v@v))
    assert abs(evar-eh)<1e-7, (evar,eh)
    return idx, co, {"pool_size":count,"pool_variational_Eh":evar,
        "pool_checked_Eh":eh,"dets_sha256":hashlib.sha256(payload).hexdigest()}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dice",type=Path)
    parser.add_argument("--archived-trials",type=Path,help="baseline results.json to replay original warm starts")
    parser.add_argument("--ring",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=Path("results.json"))
    parser.add_argument("--seeds",default="19,37,53,71,89")
    parser.add_argument("--warmup",type=int,default=64)
    parser.add_argument("--steps",type=int,default=16)
    parser.add_argument("--cycles",type=int,default=3)
    parser.add_argument("--k",type=int,default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    t_start = perf_counter()
    inp = args.ring / "circuit" / "FCIDUMP"
    qa = args.ring / "USCI" / "usci_circuit" / "circuit.qasm"
    qb = args.ring / "USCI" / "usci_qasm_sim" / "circuit.qasm"
    sha = {str(p.relative_to(args.ring)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (inp,qa,qb)}
    expected_sha = [
        '05a27e815393f3fc57d99896efc716986ddf6081c69d6797ef9c13bc4b2a644b',
        'bc8a800849aac4720bb5b97e82309b5c677ff4a4328416342fd1723fc282ad70',
        'ab0c0d0ed23a5411ddb21718c1534edfc1680984b9a5e815f8bad0e84aeed6e4',
    ]
    if list(sha.values()) != expected_sha:
        raise ValueError('Input hashes differ from the pinned H10 ring benchmark')
    n, labels, H, E, F = load_space(inp)
    print("FCI",E,"seconds",perf_counter()-t_start,flush=True)
    model = Model(ModelConfig(inp,ref_energy=E))
    packs = pack_int(torch.from_numpy(((labels[:,None] >> np.arange(2*n)) & 1).astype("uint8")),1)
    probe = np.random.default_rng(7).integers(len(labels))
    # Full static diagonal sign/order check: the projected-action check below also checks off-diagonals.
    check = np.zeros(len(labels)); check[probe]=1.
    assert abs(float(model.diagonal_term(packs[probe:probe+1])[0].real)-H(check)[probe])<1e-10
    hfid = int(np.flatnonzero(labels==(1<<10)-1)[0])
    if args.archived_trials and args.dice:
        parser.error("--archived-trials and --dice are mutually exclusive")
    if args.archived_trials:
        record = json.loads(args.archived_trials.read_text())
        assert record['input_SHA256'] == sha
        lookup = {int(label): index for index,label in enumerate(labels)}
        trials = []
        for tag in ('USCI_A','USCI_B','HCI_cap'):
            src = record['results'][tag]['trial']
            trials.append((tag,
                np.array([lookup[k] for k in src["labels_q0_lsb"]]),
                np.asarray(src["signed_coeff"]), {}))
    elif args.dice:
        ii,cc,dice = read_signed_dice(args.dice, labels, H)
        dice.update(support_input_mass=float(sum(abs(cc[:args.k])**2)),
            dice_code="f0f0850de73f2f02953ff6552315889d47255b6f",epsilon1=0.001)
        ii,cc=ii[:args.k],cc[:args.k]
        trials=[("Dice_raw",ii,cc,dice),
            ("Dice_Ritz",ii,ritz_on_labels(H,ii,len(labels)),dice)]
    else:
        trials = []
        for tag,q in [("USCI_A",qa),("USCI_B",qb)]:
            t_start = perf_counter()
            sv, counts = qasm_state(q)
            all_v = sv[labels]
            assert 1-np.vdot(all_v,all_v) < 1e-10
            coeff_indices = np.lexsort((labels,-abs(all_v)))[:args.k]
            raw = all_v[coeff_indices]
            trials.append((tag,coeff_indices,raw,{**counts,
                 "input_nonzero":int(np.count_nonzero(abs(all_v)>1e-10)),
                 "support_input_mass":float(np.vdot(raw,raw)),"seed_preparation_seconds":perf_counter()-t_start}))
        trials = [(tag + "_Ritz", ii, ritz_on_labels(H, ii, len(labels)), extra) for tag, ii, cc, extra in trials]
    out = {"haar_code_base":HAAR_PIN, "qiankun_nominal_commit":QASM_PIN,"input_SHA256":sha, "FCI_Eh":E,
           "args":vars(args)|{"ring":str(args.ring),"output":str(args.output),"dice":str(args.dice),"archived_trials":str(args.archived_trials)}, "results":{}}
    for tag, ii, cc, extra in trials:
        info = {"input":extra, "runs":[]}
        out["results"][tag] = info
        if cc is not None:
            cc = cc*np.sign(cc[np.argmax(abs(cc))]) / np.linalg.norm(cc)
            tr = np.zeros(len(labels))
            tr[ii]=cc
            info["trial"] = metrics(tr,H,E,F) | {"labels_q0_lsb":labels[ii].tolist(),"signed_coeff":cc.tolist()}
        for seed in map(int,args.seeds.split(",")):
            r = one_arm(model,packs,labels,H,E,F,args.k,seed,args.warmup,args.steps,args.cycles,ii,cc,support_details=bool(args.archived_trials))
            info["runs"].append(r)
            print(tag,seed,[round(y["error_mEh"],3) for y in r["cycles"]],flush=True)
            args.output.write_text(json.dumps(out,indent=2)+"\n")
if __name__ == "__main__":
    main()
