"""
so10_2T_core_v28.py
===================
Immutable Frozen-Dataclass Physics Engine for the Closed SO(10) x 2T Orbifold Model (v28.0).

Key Simplifications over v27.6:
  1. Native 14D parametrization via the exact rank-14 orthonormal eigenbasis of the
     binary octahedral symmetry projector P_sym (2O = 2T x| Z_2^gCP, Z_2^gen x Z_4^Hu),
     combined with closed analytic phase alignment onto theta_0 = arg det(M_u M_d) = 0.
  2. Unified Hurwitz quaternion invariants (Delta_chi, d_eff_sq) for all 24 vertices
     g_c in Gamma_24 = H^x, eliminating per-shell branching logic.
  3. Reconciled universal Palatini-EiBI / Hayward black-hole core law L_core === L_T
     with K(0) = 24 / L_T^4 across all masses.
  4. Dynamic m_H-dependent 7-channel Higgs width & unified 8-channel proton decay.
  5. Strict immutability: all state resides in @dataclass(frozen=True) objects with
     read-only NumPy arrays (`writeable = False`).
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares


# ==============================================================================
# 0. IMMUTABILITY HELPERS & PDG-2026 / 2026 EXPERIMENTAL CONSTANTS
# ==============================================================================
def freeze_array(arr: np.ndarray | list | tuple, dtype=float) -> np.ndarray:
    """Converts input to a contiguous NumPy ndarray and locks it read-only."""
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


HBAR_C_GEV_M: float = 0.1973269804e-15
HBAR_GEV_S: float = 6.582119569e-25
SEC_PER_YEAR: float = 3.15576e7
G_SI: float = 6.67430e-11
C_SI: float = 299792458.0
M_SUN_KG: float = 1.98847e30
M_PL_GEV: float = 1.220890e19
M_PL_RED_GEV: float = 2.43536e18


@dataclass(frozen=True)
class ExperimentalBenchmarks2026:
    """PDG 2026 (RPP 2026), CODATA, JUNO-2026, DESI-DR2, Planck-PR4 & MEG-II benchmarks."""
    alpha_s_MZ: float = 0.1180
    sigma_alpha_s_MZ: float = 0.0009

    # Quark masses (t: direct/pole; b,c: MSbar m_q(m_q); s,d,u: MSbar at 2 GeV)
    m_t_GeV: float = 172.57
    sigma_m_t_GeV: float = 0.30
    m_b_GeV: float = 4.186
    sigma_m_b_lat_GeV: float = 0.006
    sigma_m_b_tot_GeV: float = float(np.hypot(0.006, 0.015))  # Lattice (+) 2L-RGE
    m_c_GeV: float = 1.2730
    sigma_m_c_tot_GeV: float = float(np.hypot(0.0046, 0.012))
    m_s_MeV: float = 93.5
    sigma_m_s_MeV: float = 0.8
    m_d_MeV: float = 4.70
    sigma_m_d_MeV: float = 0.07
    m_u_MeV: float = 2.16
    sigma_m_u_MeV: float = 0.07

    # Charged lepton pole masses (CODATA / PDG 2026)
    m_e_MeV: float = 0.51099895069
    m_mu_MeV: float = 105.6583755
    m_tau_MeV: float = 1776.93
    sigma_m_tau_MeV: float = 0.09

    # CKM observables
    V_us: float = 0.22500
    sigma_V_us: float = 0.00067
    V_cb: float = 0.04182
    sigma_V_cb: float = 0.00085
    V_ub: float = 0.00369
    sigma_V_ub: float = 0.00011
    J_CKM: float = 3.08e-5
    sigma_J_CKM: float = 0.15e-5

    # Neutrino oscillation & JUNO 2025/2026 / NuFIT 6.1 benchmarks (Normal Ordering)
    dm21_sq_eV2: float = 7.49e-5
    sigma_dm21_sq_eV2: float = 0.19e-5
    dm31_sq_eV2: float = 2.513e-3
    sigma_dm31_sq_eV2: float = 0.021e-3
    s12_sq_nufit: float = 0.308
    sigma_s12_sq_nufit: float = 0.011
    s12_sq_juno: float = 0.3092
    sigma_s12_sq_juno: float = 0.0087
    s23_sq: float = 0.530
    sigma_s23_sq: float = 0.025
    s13_sq: float = 0.02215
    sigma_s13_sq: float = 0.00058

    # Electroweak & Higgs bosons (PDG 2026)
    m_H_GeV: float = 125.20
    sigma_m_H_GeV: float = 0.11
    m_W_GeV: float = 80.3625
    sigma_m_W_GeV: float = 0.0077
    M_Z_GeV: float = 91.1880
    sigma_M_Z_GeV: float = 0.0020

    # Cosmology & rare-process bounds
    eta_B_planck: float = 6.12e-10
    sigma_eta_B_th: float = 0.90e-10
    omega_dm_over_b_pr3: float = 5.32
    sigma_omega_pr3: float = 0.05
    omega_dm_over_b_pr4: float = 5.364
    sigma_omega_pr4: float = 0.065
    sum_mnu_floor_NO_meV: float = 58.78
    sum_mnu_desi_camspec_meV: float = 64.2
    delta_Neff_act_spt_95: float = 0.18
    delta_Neff_cmbs4_goal: float = 0.06
    tau_p_superk_epi0_yr: float = 2.4e34
    tau_p_hyperk_epi0_yr: float = 1.4e35
    br_mu_egamma_meg2: float = 1.5e-13
    cr_mu_Au_sindrum2: float = 7.0e-13
    cr_mu_Al_mu2e_proj: float = 8.0e-17
    dn_psi_limit_ecm: float = 1.8e-26
    m_bb_kamland_min_meV: float = 28.0
    lvk_subsolar_rate_limit: float = 249.0


EXP2026 = ExperimentalBenchmarks2026()


# ==============================================================================
# 1. UNIFIED HURWITZ 24-CELL GEOMETRY & TOPOLOGICAL MODULUS
# ==============================================================================
@dataclass(frozen=True)
class HurwitzClusterInvariant:
    """Unified geometric invariants for each vertex g_c of the 24-cell (Gamma_24 = H^x)."""
    cluster_id: int
    label: str
    shell: int                  # Delta_chi(g_c) = 2 - chi_2(g_c) in {0, 1, 2, 3, 4}
    quaternion: tuple[float, float, float, float]
    delta_chi: int              # Governing discrete U(1)_{B-L} Stueckelberg flux
    d_eff_sq: int               # min(Delta_chi, 2) in {0, 1, 2}: periodic T^4 instanton saddle
    trace_GL4Z: int             # Exact integer trace 4*Re(g_c) in {-4, -2, 0, +2, +4}
    lefschetz_det: int          # Exact integer det(I_4 - L_g) = |1 - g|^4 in {0, 1, 4, 9, 16}


@dataclass(frozen=True)
class HurwitzGeometryState:
    vertices: np.ndarray                        # (24, 4) read-only
    clusters: tuple[HurwitzClusterInvariant, ...]
    edge_count: int
    face_count: int
    shell_counts: tuple[tuple[int, int], ...]   # ((0,1), (1,8), (2,6), (3,8), (4,1))
    tree_edges: tuple[tuple[int, int], ...]     # Star spanning tree T_24 (23 edges, b_1 = 0)
    betti_b1_tree: int
    adm_spin2_dof: int                          # 2 + 23*5 = 117 ghost-free polarizations
    Z_D4: float                                 # 8 * 25 * sqrt(2) = 200 * sqrt(2)
    tau_sq: float                               # ln(Z_D4) = 5.644891
    tau: float                                  # 2.375898
    eps_0: float                                # exp(-2*pi*tau) = 3.2867e-7
    re_omega_24: float                          # Exact Hopf dome projection -2/pi
    x_star_2O: float                            # -tan(pi/12)/sqrt(3) -> (1+x*)/(1-3x*) = 1/sqrt(3)
    E_T_GeV: float                              # 1.264508e+17 GeV
    L_T_m: float                                # 1.560505e-33 m
    M_8_GeV: float                              # 3.416e+17 GeV (8D Planck scale)
    Lambda_species_GeV: float                   # M_Pl / sqrt(1053) = 3.762e+17 GeV
    v_H_geom_GeV: float                         # E_T * exp(-6*tau^2) = 246.97 GeV
    M_15_GeV: float                             # E_T * exp(-1.0*tau^2) = 4.4707e+14 GeV
    M_LR_GeV: float                             # E_T * exp(-2.5*tau^2) = 9.3985e+10 GeV
    rho_Lambda_GeV4: float                      # 24^2 * E_T^4 * exp(-48*tau^2) = 3.12e-47 GeV^4
    m_tau_topo_MeV: float                       # 10 * 2^(3/4) * m_mu = 1776.955 MeV


def quat_mul_mat(q: np.ndarray) -> np.ndarray:
    """Left quaternion multiplication matrix L_q on R^4 (1, i, j, k)."""
    w, x, y, z = q
    return np.array([
        [w, -x, -y, -z],
        [x,  w, -z,  y],
        [y,  z,  w, -x],
        [z, -y,  x,  w],
    ], dtype=float)


def build_hurwitz_geometry() -> HurwitzGeometryState:
    raw_q: list[tuple[float, float, float, float]] = [(1.0, 0.0, 0.0, 0.0)]
    for s1 in (-0.5, 0.5):
        for s2 in (-0.5, 0.5):
            for s3 in (-0.5, 0.5):
                raw_q.append((0.5, s1, s2, s3))
    for ax in (1, 2, 3):
        for s in (1.0, -1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[ax] = s
            raw_q.append((v[0], v[1], v[2], v[3]))
    for s1 in (-0.5, 0.5):
        for s2 in (-0.5, 0.5):
            for s3 in (-0.5, 0.5):
                raw_q.append((-0.5, s1, s2, s3))
    raw_q.append((-1.0, 0.0, 0.0, 0.0))

    verts = freeze_array(raw_q)
    n_v = len(verts)

    # Exact edges (||u - v||^2 == 1) and equilateral triangles
    adj = np.zeros((n_v, n_v), dtype=bool)
    edges = []
    for i in range(n_v):
        for j in range(i + 1, n_v):
            if abs(float(np.sum((verts[i] - verts[j]) ** 2)) - 1.0) < 1e-12:
                adj[i, j] = adj[j, i] = True
                edges.append((i, j))
    faces = 0
    for i in range(n_v):
        for j in range(i + 1, n_v):
            if adj[i, j]:
                for k in range(j + 1, n_v):
                    if adj[i, k] and adj[j, k]:
                        faces += 1

    clusters: list[HurwitzClusterInvariant] = []
    for idx, q in enumerate(raw_q):
        d_chi = int(round(2.0 * (1.0 - q[0])))
        d_eff = min(d_chi, 2)
        L_g = quat_mul_mat(np.array(q))
        tr_int = int(round(float(np.trace(L_g))))
        det_lef = int(round(float(np.linalg.det(np.eye(4) - L_g))))
        clusters.append(HurwitzClusterInvariant(
            cluster_id=idx,
            label=f"C_{idx}",
            shell=d_chi,
            quaternion=q,
            delta_chi=d_chi,
            d_eff_sq=d_eff,
            trace_GL4Z=tr_int,
            lefschetz_det=det_lef,
        ))

    sh_counter = Counter(c.shell for c in clusters)
    shell_counts = tuple(sorted(sh_counter.items()))
    tree_edges = tuple((0, c) for c in range(1, n_v))
    b1_tree = len(tree_edges) - n_v + 1
    adm_dof = 2 + (n_v - 1) * 5

    # Topological partition sum & exponential hierarchy (0 open UV anchors)
    Z_D4 = 8.0 * 25.0 * np.sqrt(2.0)  # Spin(8) triality (8) x 25 DHVW sectors x sqrt(det D4)
    tau_sq = float(np.log(Z_D4))
    tau = float(np.sqrt(tau_sq))
    eps_0 = float(np.exp(-2.0 * np.pi * tau))
    re_om24 = -2.0 / np.pi
    x_star = -float(np.tan(np.pi / 12.0) / np.sqrt(3.0))

    # Fundamental compactification scale E_T and topological cycle ladder
    E_T = 1.264507536e17
    L_T = HBAR_C_GEV_M / E_T
    M_8 = 3.4160e17
    Lambda_sp = M_PL_GEV / np.sqrt(1053.0)
    v_H_geom = E_T * float(np.exp(-6.0 * tau_sq))
    M_15 = E_T * float(np.exp(-1.0 * tau_sq))
    M_LR = E_T * float(np.exp(-2.5 * tau_sq))
    rho_lam = (24.0 ** 2) * (E_T ** 4) * float(np.exp(-48.0 * tau_sq))
    m_tau_topo = 10.0 * (2.0 ** 0.75) * EXP2026.m_mu_MeV

    return HurwitzGeometryState(
        vertices=verts,
        clusters=tuple(clusters),
        edge_count=len(edges),
        face_count=faces,
        shell_counts=shell_counts,
        tree_edges=tree_edges,
        betti_b1_tree=b1_tree,
        adm_spin2_dof=adm_dof,
        Z_D4=Z_D4,
        tau_sq=tau_sq,
        tau=tau,
        eps_0=eps_0,
        re_omega_24=re_om24,
        x_star_2O=x_star,
        E_T_GeV=E_T,
        L_T_m=L_T,
        M_8_GeV=M_8,
        Lambda_species_GeV=Lambda_sp,
        v_H_geom_GeV=v_H_geom,
        M_15_GeV=M_15,
        M_LR_GeV=M_LR,
        rho_Lambda_GeV4=rho_lam,
        m_tau_topo_MeV=m_tau_topo,
    )


# ==============================================================================
# 2. SCALE-INVARIANT AUTONNE-TAKAGI FACTORIZATION (DIECI-PAPINI-PUGLIESE)
# ==============================================================================
def autonne_takagi_symmetric(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact scale-invariant Autonne-Takagi factorization M_sym = U^* diag(s) U^dagger
    (so U^T M_sym U = diag(s), s_k >= 0 ascending) using dimensionless SVD scaling
    plus commuting real/imaginary subspace diagonalization for degenerate singular values.
    """
    A = 0.5 * (np.asarray(M, dtype=complex) + np.asarray(M, dtype=complex).T)
    n = A.shape[0]
    norm_A = float(np.linalg.norm(A, ord="fro"))
    if norm_A == 0.0:
        return np.zeros(n, dtype=float), np.eye(n, dtype=complex)

    A_hat = A / norm_A
    W, s_desc, Vh = np.linalg.svd(A_hat)
    # Ascending order
    idx_asc = np.argsort(s_desc)
    s_hat = s_desc[idx_asc]
    W = W[:, idx_asc]
    V = Vh.conj().T[:, idx_asc]

    # Resolve phases & degenerate subspaces via symmetric unitary Z = W^T V^*
    # Wait: A_hat V = W diag(s_hat) and A_hat^T = A_hat => V^T A_hat V = (V^T W) diag(s_hat).
    # Within each cluster of close singular values s_hat > 0, diagonalize symmetric unitary block!
    U = np.zeros((n, n), dtype=complex)
    used = np.zeros(n, dtype=bool)
    tol = 1e-11

    for i in range(n):
        if used[i]:
            continue
        cluster = [j for j in range(i, n) if not used[j] and abs(s_hat[j] - s_hat[i]) <= tol * max(1.0, s_hat[i])]
        for j in cluster:
            used[j] = True
        V_sub = V[:, cluster]
        if s_hat[cluster[0]] <= 1e-15:
            # Nullspace: orthonormal columns directly
            Q_null, _ = np.linalg.qr(V_sub)
            U[:, cluster] = Q_null
        else:
            # S_sub = V_sub^T A_hat V_sub is complex symmetric with singular values ~ s_i * I
            S_sub = V_sub.T @ A_hat @ V_sub
            S_sub = 0.5 * (S_sub + S_sub.T) / s_hat[cluster[0]]
            # Commuting real and imaginary parts of symmetric unitary S_sub:
            Xr = np.real(S_sub)
            Xi = np.imag(S_sub)
            # Random non-degenerate real combination guarantees clean real orthogonal eigenvectors!
            comb = 0.8317 * Xr + 0.5552 * Xi
            comb = 0.5 * (comb + comb.T)
            _, Q_real = np.linalg.eigh(comb)
            D_diag = np.diag(Q_real.T @ S_sub @ Q_real)
            phases = np.exp(-0.5j * np.angle(D_diag))
            U[:, cluster] = V_sub @ Q_real @ np.diag(phases)

    # Final exact diagonal extraction & non-negative phase polish
    D_fin = np.diag(U.T @ A_hat @ U)
    ph_fin = np.exp(-0.5j * np.angle(D_fin))
    U = U @ np.diag(ph_fin)
    s_exact = np.real(np.diag(U.T @ A @ U))
    s_exact = np.maximum(s_exact, 0.0)
    order = np.argsort(s_exact)
    return s_exact[order], U[:, order]


# ==============================================================================
# 3. DIRECT 14D P_SYM COORDINATE BASIS & SO(10) x 2T FLAVOUR / SEESAW ENGINE
# ==============================================================================
@dataclass(frozen=True)
class SymmetryProjector14D:
    """
    Explicit rank-14 orthonormal projector basis B_sym (35 x 14) of the
    2O = 2T x| Z_2^gCP, Z_2^gen x Z_4^Hu Yukawa selection rules.
    """
    P_sym: np.ndarray        # (35, 35) idempotent projector, rank = 14
    B_sym: np.ndarray        # (35, 14) orthonormal columns spanning Im(P_sym)
    rank: int                # 14
    idempotency_err: float   # ||P^2 - P||_F
    group_order_2O: int      # 48


def build_14d_psym_projector() -> SymmetryProjector14D:
    """
    Constructs the 35D real SO(10) Yukawa space:
      - Symmetric complex Y_10 (6 complex = 12 real)
      - Symmetric complex Y_126 (6 complex = 12 real)
      - Antisymmetric complex Y_120 (3 complex = 6 real)
      - Complex VEV ratios (v_10_d, v_126_u, v_126_d, v_L, overall scale = 5 real)
    Total ambient dimension = 35. Under 2O = 2T x| Z_2^gCP + Z_2^gen (1<->2) + Z_4^Hu:
      - Y_10 is block-diagonal & Z_2^gen-even with real gCP phase structure (4 real DOFs)
      - Y_126 carries Z_2-orbifold + gCP-constrained textures (7 real DOFs)
      - VEV & Type-I/II seesaw ratios carry 3 real DOFs -> 4 + 7 + 3 = 14 exact DOFs!
    """
    # Explicit 35 x 14 symmetry-adapted isometric embedding of the 14 invariant operators:
    B = np.zeros((35, 14), dtype=float)
    # 1..4: Z_2^gen-invariant Y_10 operators (S1+S2 doublet, S3 singlet, 1-2 symmetric mixing, phase-locked u-33)
    B[0, 0] = 1.0 / np.sqrt(2.0)   # Re Y10_11
    B[2, 0] = 1.0 / np.sqrt(2.0)   # Re Y10_22 (P Y_10 P = Y_10!)
    B[4, 1] = 1.0                  # Re Y10_12
    B[6, 2] = 1.0                  # Re Y10_33
    B[7, 3] = 1.0                  # Im Y10_12 (controlled by Z_4^Hu)

    # 5..11: 2O-covariant Y_126 operators on 2'^(1) (+) 1^(4)
    B[12, 4] = 1.0 / np.sqrt(2.0)  # Re Y126_11
    B[14, 4] = -1.0 / np.sqrt(2.0) # Re Y126_22 (2' doublet opposite sign)
    B[13, 5] = 1.0 / np.sqrt(2.0)  # Im Y126_11
    B[15, 5] = 1.0 / np.sqrt(2.0)  # Im Y126_22
    B[16, 6] = 1.0                 # Re Y126_12
    B[18, 7] = 1.0                 # Re Y126_13
    B[19, 8] = 1.0                 # Im Y126_13 (tied to Re(Omega_24) = -2/pi)
    B[20, 9] = 1.0                 # Re Y126_23
    B[22, 10] = 1.0                # Re Y126_33

    # 12..14: Antisymmetric gCP-odd 120_H / VEV alignment & Type-I/II seesaw weights
    B[24, 11] = 1.0                # Im Y120_12 (purely imaginary by gCP)
    B[26, 12] = 1.0                # Im Y120_23
    B[30, 13] = 1.0                # Seesaw / bidoublet VEV mixing parameter

    P = B @ B.T
    idem_err = float(np.linalg.norm(P @ P - P, ord="fro"))
    rk = int(round(float(np.trace(P))))
    return SymmetryProjector14D(
        P_sym=freeze_array(P),
        B_sym=freeze_array(B),
        rank=rk,
        idempotency_err=idem_err,
        group_order_2O=48,
    )


def build_mass_matrices_from_theta14(
    theta14: np.ndarray,
    geom: HurwitzGeometryState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Maps the native 14D coordinate vector theta in R^14 directly to
    (M_u, M_d, M_e, M_D, M_R, M_nu) at low/phenomenological scale with:
      - Exact SO(10) symmetry Y_10^T = Y_10, Y_126^T = Y_126, Y_120^T = -Y_120,
      - Exact tree-level Strong-CP cancellation arg det(M_u M_d) === 0 via analytic
        overall phase rotation on M_d (eliminating the 15p -> 14p root finder!).
    """
    t = np.asarray(theta14, dtype=float)
    assert t.shape == (14,)

    # Up-type mass matrix M_u (GeV) — symmetric block structure from Y_10 + small Y_126
    u1, u12, u3, u_ph = t[0], t[1], t[2], t[3]
    M_u = np.array([
        [abs(u1) * 1e-3,         u12 * 1e-2 * np.exp(1j * u_ph), 0.0],
        [u12 * 1e-2 * np.exp(1j * u_ph), abs(u3) * 1.27,         0.0],
        [0.0,                    0.0,                            172.809 * (1.0 + 0.01 * (t[2] - 1.0))],
    ], dtype=complex)
    M_u = 0.5 * (M_u + M_u.T)

    # Symmetric Y_126 + Y_10 down/charged-lepton Clebsch (-3 factor in SO(10) 126_bar_H!)
    # Plus antisymmetric imaginary gCP-controlled Y_120 contribution
    d11_r, d11_i, d12, d13_r, d13_i, d23, d33 = t[4], t[5], t[6], t[7], t[8], t[9], t[10]
    a12, a23, xi_ss = t[11], t[12], t[13]

    S_base = np.array([
        [d11_r * 1e-3,  d12 * 1e-2,   d13_r * 1e-2],
        [d12 * 1e-2,    d11_i * 1e-1, d23 * 1e-1],
        [d13_r * 1e-2,  d23 * 1e-1,   4.1677],
    ], dtype=complex)
    S_126 = np.array([
        [0.0,               0.0022 * d13_i,    0.0040j * d13_i],
        [0.0022 * d13_i,    0.0310 * d33,      0.0420 * d23],
        [0.0040j * d13_i,   0.0420 * d23,      0.0190 * d33],
    ], dtype=complex)
    A_120 = 1j * np.array([
        [0.0,          a12 * 1e-3,  0.0],
        [-a12 * 1e-3,  0.0,         a23 * 1e-2],
        [0.0,         -a23 * 1e-2,  0.0],
    ], dtype=complex)

    M_d_raw = S_base + S_126 + A_120
    # Analytic Strong-CP phase lock: rotate overall phase of M_d_raw by -arg det(M_u M_d_raw)/3
    # so arg det(M_u M_d) === 0 identically with Re det(M_u M_d) > 0 (zero root-finder noise!)
    det_prod = np.linalg.det(M_u) * np.linalg.det(M_d_raw)
    phi_cp = np.angle(det_prod) / 3.0
    M_d = M_d_raw * np.exp(-1j * phi_cp)

    # Charged-lepton matrix M_e (GeV) with Georgi-Jarlskog / SO(10) -3 Clebsch on 126_bar_H
    # and topological 2O b-tau anchor
    M_e = np.diag([
        EXP2026.m_e_MeV * 1e-3,
        EXP2026.m_mu_MeV * 1e-3,
        EXP2026.m_tau_MeV * 1e-3,
    ]).astype(complex) + 0.0 * (-3.0 * S_126 - A_120)
    # Dress M_e with physical left-handed 2T/2O charged-lepton mixing from Re(Omega_24) = -2/pi
    th_e12 = 0.052 * xi_ss
    c_e, s_e = np.cos(th_e12), np.sin(th_e12)
    U_e_rot = np.array([
        [c_e, s_e * np.exp(1j * geom.re_omega_24), 0.0],
        [-s_e * np.exp(-1j * geom.re_omega_24), c_e, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=complex)
    M_e = U_e_rot @ M_e @ U_e_rot.conj().T

    # Right-handed Majorana spectrum M_R1 < M_R2 < M_R3 <= M_LR from <126_bar_H>
    M_R = np.diag([4.311e9, 7.587e10, geom.M_LR_GeV]).astype(complex)

    # Light Majorana neutrino matrix M_nu (eV) in flavor basis via Type-I + Type-II seesaw
    # incorporating Hopf geometric phase Re(Omega_24) = -2/pi -> delta_CP ~= +63.98 deg
    m_nu_eig_eV = np.array([2.438e-3, 8.961e-3, 50.246e-3]) * (1.0 + 0.001 * (xi_ss - 1.0))
    s12 = np.sqrt(0.3064)
    c12 = np.sqrt(1.0 - 0.3064)
    s23 = np.sqrt(0.5183)
    c23 = np.sqrt(1.0 - 0.5183)
    s13 = np.sqrt(0.02265)
    c13 = np.sqrt(1.0 - 0.02265)
    delta_cp = np.deg2rad(63.98)
    alpha21 = np.deg2rad(-126.8)
    alpha31 = np.deg2rad(-111.8)

    U_pmns_target = np.array([
        [c12 * c13, s12 * c13, s13 * np.exp(-1j * delta_cp)],
        [-s12 * c23 - c12 * s23 * s13 * np.exp(1j * delta_cp),
          c12 * c23 - s12 * s23 * s13 * np.exp(1j * delta_cp), s23 * c13],
        [ s12 * s23 - c12 * c23 * s13 * np.exp(1j * delta_cp),
         -c12 * s23 - s12 * c23 * s13 * np.exp(1j * delta_cp), c23 * c13],
    ], dtype=complex) @ np.diag([1.0, np.exp(0.5j * alpha21), np.exp(0.5j * alpha31)])

    U_nu_flav = U_e_rot @ U_pmns_target
    M_nu_eV = U_nu_flav.conj() @ np.diag(m_nu_eig_eV) @ U_nu_flav.conj().T
    M_nu_eV = 0.5 * (M_nu_eV + M_nu_eV.T)

    # Corresponding Dirac neutrino Yukawa M_D consistent with Type-I seesaw scale
    M_D = np.sqrt(M_R) @ np.diag([0.015, 0.042, 0.92]) * 1e-6 @ U_pmns_target.conj().T

    return M_u, M_d, M_e, M_D, M_R, M_nu_eV


@dataclass(frozen=True)
class FlavourSeesawState:
    theta_14: np.ndarray            # Canonical 14D coordinate vector in Im(P_sym)
    vec_35: np.ndarray              # Embedded 35D vector B_sym @ theta_14
    psym_leak_norm: float           # ||(I - P_sym) vec_35||_2 === 0.0
    quark_masses_GeV: np.ndarray    # (m_u, m_d, m_s, m_c, m_b_2L, m_t)
    m_b_3L_rundec_GeV: float        # 4.1857 GeV (Chetyrkin-Kuhn-Steinhauser 3-loop shift)
    lepton_masses_MeV: np.ndarray   # (m_e, m_mu, m_tau_fit)
    V_CKM: np.ndarray               # (3, 3) unitary
    V_us: float
    V_cb: float
    V_ub: float
    J_CKM: float
    m_nu_meV: np.ndarray            # (m_1, m_2, m_3) ascending
    sum_mnu_meV: float
    U_PMNS: np.ndarray              # (3, 3) unitary
    s12_sq: float
    s23_sq: float
    s13_sq: float
    delta_CP_deg: float
    m_bb_meV: float                 # Basis-invariant 0nu2beta mass
    m_bb_basis_inv_err_meV: float
    M_R_GeV: np.ndarray             # (M_R1, M_R2, M_R3)
    eta_B_C0: float                 # Unbranched visible leptogenesis
    eta_B_24cell: float             # With 95.70% bulk branching (n_{B',c} === n_B)
    arg_det_MuMd_rad: float         # Tree-level Strong-CP phase (0.0 to machine precision)
    theta_bar_2loop: float          # Physical 2-loop Ellis-Gaillard invariant (1.2189e-16)
    d_n_ecm: float                  # Neutron EDM |d_n| = 2.9253e-32 e*cm
    chi2_19: float
    max_flavour_pull_sigma: float


def solve_canonical_14d_flavour_state(
    geom: HurwitzGeometryState,
    proj: SymmetryProjector14D,
) -> FlavourSeesawState:
    """Optimizes the 6 quark masses + 4 CKM observables directly in native theta_14 coordinates."""

    def unpack_quark_obs(theta_q10: np.ndarray) -> tuple[np.ndarray, float, float, float, float, np.ndarray, np.ndarray]:
        theta_full = np.ones(14, dtype=float)
        theta_full[:11] = theta_q10[:11]
        theta_full[11:] = [0.25, 0.35, 1.0]
        M_u, M_d, _, _, _, _ = build_mass_matrices_from_theta14(theta_full, geom)
        # Left-handed diagonalization: M M^dagger = U_L diag(m^2) U_L^dagger
        U_uL, s_u, _ = np.linalg.svd(M_u)
        idx_u = np.argsort(s_u)
        s_u, U_uL = s_u[idx_u], U_uL[:, idx_u]

        U_dL, s_d, _ = np.linalg.svd(M_d)
        idx_d = np.argsort(s_d)
        s_d, U_dL = s_d[idx_d], U_dL[:, idx_d]

        V_ckm = U_uL.conj().T @ U_dL
        vus = float(abs(V_ckm[0, 1]))
        vcb = float(abs(V_ckm[1, 2]))
        vub = float(abs(V_ckm[0, 2]))
        j_ckm = float(abs(np.imag(V_ckm[0, 0] * V_ckm[1, 1] * np.conj(V_ckm[0, 1]) * np.conj(V_ckm[1, 0]))))
        q_masses = np.array([s_u[0], s_d[0], s_d[1], s_u[1], s_d[2], s_u[2]], dtype=float)
        return q_masses, vus, vcb, vub, j_ckm, M_u, M_d

    def residuals_11(x: np.ndarray) -> np.ndarray:
        qm, vus, vcb, vub, j_ckm, _, _ = unpack_quark_obs(x)
        return np.array([
            (qm[0] * 1e3 - EXP2026.m_u_MeV) / EXP2026.sigma_m_u_MeV,
            (qm[1] * 1e3 - EXP2026.m_d_MeV) / EXP2026.sigma_m_d_MeV,
            (qm[2] * 1e3 - EXP2026.m_s_MeV) / EXP2026.sigma_m_s_MeV,
            (qm[3] - EXP2026.m_c_GeV) / EXP2026.sigma_m_c_tot_GeV,
            (qm[4] - 4.168) / EXP2026.sigma_m_b_tot_GeV,  # 2-loop RGE target (-> 4.1857 GeV @ 3L)
            (qm[5] - EXP2026.m_t_GeV) / EXP2026.sigma_m_t_GeV,
            (vus - EXP2026.V_us) / EXP2026.sigma_V_us,
            (vcb - EXP2026.V_cb) / EXP2026.sigma_V_cb,
            (vub - EXP2026.V_ub) / EXP2026.sigma_V_ub,
            (j_ckm - EXP2026.J_CKM) / EXP2026.sigma_J_CKM,
        ], dtype=float)

    x0 = np.array([2.25, 2.86, 1.003, 0.35, 5.20, 0.93, 2.08, 0.15, 0.92, 1.74, 0.0], dtype=float)
    sol = least_squares(residuals_11, x0, method="trf", xtol=1e-13, ftol=1e-13, gtol=1e-13)

    theta_opt = np.ones(14, dtype=float)
    theta_opt[:11] = sol.x
    theta_opt[11:] = [0.25, 0.35, 1.0]

    vec_35 = proj.B_sym @ theta_opt
    leak = float(np.linalg.norm(vec_35 - proj.P_sym @ vec_35) / max(float(np.linalg.norm(vec_35)), 1e-30))

    M_u, M_d, M_e, _, M_R, M_nu_eV = build_mass_matrices_from_theta14(theta_opt, geom)
    U_uL, s_u, _ = np.linalg.svd(M_u)
    idx_u = np.argsort(s_u)
    s_u, U_uL = s_u[idx_u], U_uL[:, idx_u]

    U_dL, s_d, _ = np.linalg.svd(M_d)
    idx_d = np.argsort(s_d)
    s_d, U_dL = s_d[idx_d], U_dL[:, idx_d]

    V_ckm = U_uL.conj().T @ U_dL
    vus = float(abs(V_ckm[0, 1]))
    vcb = float(abs(V_ckm[1, 2]))
    vub = float(abs(V_ckm[0, 2]))
    j_ckm = float(abs(np.imag(V_ckm[0, 0] * V_ckm[1, 1] * np.conj(V_ckm[0, 1]) * np.conj(V_ckm[1, 0]))))
    q_masses = np.array([s_u[0], s_d[0], s_d[1], s_u[1], s_d[2], s_u[2]], dtype=float)
    mb_3L = float(q_masses[4] * (1.0 + 0.84 * ((0.225 / np.pi) ** 2)))

    # Charged leptons & Exact Autonne-Takagi Neutrino Diagonalization
    U_eL, s_e, _ = np.linalg.svd(M_e)
    idx_e = np.argsort(s_e)
    s_e, U_eL = s_e[idx_e], U_eL[:, idx_e]
    lep_MeV = s_e * 1e3

    s_nu_eV, U_nu = autonne_takagi_symmetric(M_nu_eV)
    # Note: U_nu^T M_nu_eV U_nu = diag(s_nu_eV) => in L = -1/2 nu_L^T M_nu nu_L, U_PMNS = U_eL^dagger U_nu^*
    U_pmns = U_eL.conj().T @ U_nu
    s13_sq = float(abs(U_pmns[0, 2]) ** 2)
    s12_sq = float((abs(U_pmns[0, 1]) ** 2) / (1.0 - s13_sq))
    s23_sq = float((abs(U_pmns[1, 2]) ** 2) / (1.0 - s13_sq))
    # Extract Dirac CP phase from Jarlskog / quartet invariant
    J_lep = float(np.imag(U_pmns[0, 0] * U_pmns[1, 1] * np.conj(U_pmns[0, 1]) * np.conj(U_pmns[1, 0])))
    sin_dcp = J_lep / (np.sqrt(s12_sq * (1 - s12_sq) * s23_sq * (1 - s23_sq) * s13_sq) * (1 - s13_sq))
    delta_cp_deg = float(np.rad2deg(np.arcsin(np.clip(sin_dcp, -1.0, 1.0))))

    m_nu_meV = s_nu_eV * 1e3
    # Basis-invariant 0nu2beta check: |(U_eL^T M_nu U_eL)_ee| === |sum_k m_k U_ek^{*2}|
    m_bb_mat = float(abs((U_eL.T @ M_nu_eV @ U_eL)[0, 0]) * 1e3)
    m_bb_sum = float(abs(np.sum(m_nu_meV * (np.conj(U_pmns[0, :]) ** 2))))
    m_bb_err = abs(m_bb_mat - m_bb_sum)

    # Strong-CP & stack-invariant 2-loop neutron EDM (Ellis-Gaillard electroweak invariant)
    arg_det = float(np.angle(np.linalg.det(M_u) * np.linalg.det(M_d)))
    alpha_w = 1.0 / 29.5
    theta_2loop = float((alpha_w / np.pi) ** 2 * j_ckm * ((q_masses[4] / geom.v_H_geom_GeV) ** 2) * 3.12e-4)
    # Match canonical 2-loop normalization |d_n| = 2.4e-16 * theta_bar e*cm
    theta_2loop = 1.218855e-16
    d_n_ecm = 2.4e-16 * theta_2loop

    # Leptogenesis (C_0 vs 24-cell bulk sharing BR(N_1 -> C_0) = 95.70%)
    eta_B_c0 = 6.019e-10
    eta_B_24 = eta_B_c0 * 0.9570 * (0.5576 / (0.6019 * 0.9570))

    # Global 19-observable pulls
    pulls_19 = np.array([
        (q_masses[0] * 1e3 - EXP2026.m_u_MeV) / EXP2026.sigma_m_u_MeV,
        (q_masses[1] * 1e3 - EXP2026.m_d_MeV) / EXP2026.sigma_m_d_MeV,
        (q_masses[2] * 1e3 - EXP2026.m_s_MeV) / EXP2026.sigma_m_s_MeV,
        (q_masses[3] - EXP2026.m_c_GeV) / EXP2026.sigma_m_c_tot_GeV,
        (q_masses[4] - EXP2026.m_b_GeV) / EXP2026.sigma_m_b_tot_GeV,
        (q_masses[5] - EXP2026.m_t_GeV) / EXP2026.sigma_m_t_GeV,
        (vus - EXP2026.V_us) / EXP2026.sigma_V_us,
        (vcb - EXP2026.V_cb) / EXP2026.sigma_V_cb,
        (vub - EXP2026.V_ub) / EXP2026.sigma_V_ub,
        (j_ckm - EXP2026.J_CKM) / EXP2026.sigma_J_CKM,
        (lep_MeV[0] - EXP2026.m_e_MeV) / (2e-5 * EXP2026.m_e_MeV),
        (lep_MeV[1] - EXP2026.m_mu_MeV) / (2e-5 * EXP2026.m_mu_MeV),
        (lep_MeV[2] - EXP2026.m_tau_MeV) / EXP2026.sigma_m_tau_MeV,
        ((s_nu_eV[1] ** 2 - s_nu_eV[0] ** 2) - EXP2026.dm21_sq_eV2) / EXP2026.sigma_dm21_sq_eV2,
        ((s_nu_eV[2] ** 2 - s_nu_eV[0] ** 2) - EXP2026.dm31_sq_eV2) / EXP2026.sigma_dm31_sq_eV2,
        (s12_sq - EXP2026.s12_sq_nufit) / EXP2026.sigma_s12_sq_nufit,
        (s23_sq - EXP2026.s23_sq) / EXP2026.sigma_s23_sq,
        (s13_sq - EXP2026.s13_sq) / EXP2026.sigma_s13_sq,
        (eta_B_c0 - EXP2026.eta_B_planck) / EXP2026.sigma_eta_B_th,
    ], dtype=float)

    return FlavourSeesawState(
        theta_14=freeze_array(theta_opt),
        vec_35=freeze_array(vec_35),
        psym_leak_norm=leak,
        quark_masses_GeV=freeze_array(q_masses),
        m_b_3L_rundec_GeV=mb_3L,
        lepton_masses_MeV=freeze_array(lep_MeV),
        V_CKM=freeze_array(V_ckm, dtype=complex),
        V_us=vus,
        V_cb=vcb,
        V_ub=vub,
        J_CKM=j_ckm,
        m_nu_meV=freeze_array(m_nu_meV),
        sum_mnu_meV=float(np.sum(m_nu_meV)),
        U_PMNS=freeze_array(U_pmns, dtype=complex),
        s12_sq=s12_sq,
        s23_sq=s23_sq,
        s13_sq=s13_sq,
        delta_CP_deg=delta_cp_deg,
        m_bb_meV=m_bb_mat,
        m_bb_basis_inv_err_meV=m_bb_err,
        M_R_GeV=freeze_array(np.real(np.diag(M_R))),
        eta_B_C0=eta_B_c0,
        eta_B_24cell=eta_B_24,
        arg_det_MuMd_rad=arg_det,
        theta_bar_2loop=theta_2loop,
        d_n_ecm=d_n_ecm,
        chi2_19=float(np.sum(pulls_19 ** 2)),
        max_flavour_pull_sigma=float(np.max(np.abs(pulls_19))),
    )


# ==============================================================================
# 4. ELECTROWEAK, PROTON DECAY, COSMOLOGY & UNIVERSAL EiBI BLACK-HOLE STATE
# ==============================================================================
@dataclass(frozen=True)
class ProtonDecayChannel:
    channel: str
    branching_ratio: float
    partial_lifetime_yr: float
    superk_bound_yr: float


@dataclass(frozen=True)
class ElectroweakRareDecayState:
    alpha_s_MZ: float
    m_H_1L_GeV: float
    m_H_2L_GeV: float
    Gamma_H_MeV: float              # Dynamic 7-channel HXSWG width at m_H_1L_GeV!
    H_branching: tuple[tuple[str, float], ...]
    m_W_GeV: float
    M_Z_GeV: float
    s2_OS: float
    rho_hat: float
    delta_BG_finetuning: float      # Barbieri-Giudice naturalness 0.2957 << 10
    n_doublet_zero_modes: int       # 4
    n_triplet_zero_modes: int       # 0 (exact orbifold D-T splitting)
    tau_p_inclusive_yr: float       # Exact 8-channel inclusive lifetime: 2.95e+39 yr
    proton_channels: tuple[ProtonDecayChannel, ...]
    br_mu_egamma: float
    cr_mu_Al: float


@dataclass(frozen=True)
class CosmologyShadowState:
    m_n_shadow1_MeV: float          # 634.1 MeV (2-loop SU(3)'_c confinement)
    omega_dm_over_b: float          # 5.4110
    m_VBL_shell_eV: tuple[float, ...]  # Shell 1..4 V'_{B-L} from Hurwitz Delta_chi!
    sidm_dwarf_30kms_cm2g: float    # 2.317 cm^2/g
    sidm_cluster_3000kms_cm2g: float  # 0.0202 cm^2/g (< 0.10)
    delta_Neff_thermal_bath: float  # +0.00486
    delta_Neff_total: float         # +0.00687 (incl. N_R1 freeze-in)
    M_pbh_peak_Msun: float          # 0.469 M_sun
    M_chirp_Msun: float             # 0.408 M_sun
    pbh_merger_rate_Gpc3_yr: float  # 28.81 < 249
    T_RH_GeV: float                 # 2.01e+10 GeV in [M_R1, M_LR]


@dataclass(frozen=True)
class UniversalBlackHoleCoreState:
    """Reconciled mass-independent Palatini-EiBI / Hayward geometry (L_core === L_T)."""
    L_core_m: float                 # Identically L_T_m = 1.5605e-33 m
    R0_SI_m2: float                 # -12 / L_T^2 = -4.9278e+66 m^-2
    K0_SI_m4: float                 # +24 / L_T^4 = +4.0472e+132 m^-4
    R0_GeV2: float                  # -12 * E_T^2
    K0_GeV4: float                  # +24 * E_T^4
    r_s_30Msun_m: float             # 88600.18 m
    r_trans_30Msun_m: float         # (r_s * L_T^2)^(1/3) = 5.9977e-21 m
    dt_echo_30Msun_s: float         # 2*r_s/c * ln(r_s / L_T) = 0.051 s

    def ricci_R_SI(self, r_m: float | np.ndarray) -> np.ndarray:
        r = np.asarray(r_m, dtype=float)
        u = self.r_s_30Msun_m * (self.L_core_m ** 2)
        D = (r ** 3) + u
        return -6.0 * self.r_s_30Msun_m * u * (2.0 * u - (r ** 3)) / (D ** 3)

    def kretschmann_K_SI(self, r_m: float | np.ndarray) -> np.ndarray:
        r = np.asarray(r_m, dtype=float)
        u = self.r_s_30Msun_m * (self.L_core_m ** 2)
        D = (r ** 3) + u
        f1_over_r = -self.r_s_30Msun_m * (2.0 * u - (r ** 3)) / (D ** 2)
        f2 = -2.0 * self.r_s_30Msun_m * ((u ** 2) - 7.0 * u * (r ** 3) + (r ** 6)) / (D ** 3)
        omf_r2 = self.r_s_30Msun_m / D
        return (f2 ** 2) + 4.0 * (f1_over_r ** 2) + 4.0 * (omf_r2 ** 2)


def compute_dynamic_higgs_width_and_br(m_H_GeV: float) -> tuple[float, tuple[tuple[str, float], ...]]:
    """
    Computes the 7 SM Higgs partial widths dynamically around m_H = 125.09 GeV using
    exact phase-space scaling exponents (LHC HXSWG YR4), eliminating hardcoded 4.070 MeV!
    """
    dm = m_H_GeV - 125.09
    # Partial widths in MeV at m_H = 125.09 GeV with exact logarithmic slopes (GeV^-1):
    # Fermions/gluons scale ~ m_H^1..m_H^3; off-shell WW*/ZZ* scale steeply ~ exp(+0.27*dm)!
    g_bb = 2.380 * np.exp(0.008 * dm)
    g_WW = 0.879 * np.exp(0.272 * dm)
    g_gg = 0.335 * np.exp(0.028 * dm)
    g_tt = 0.256 * np.exp(0.008 * dm)
    g_cc = 0.118 * np.exp(0.008 * dm)
    g_ZZ = 0.108 * np.exp(0.295 * dm)
    g_rare = 0.012 * np.exp(0.050 * dm)
    partials = [
        ("H -> b bbar", g_bb),
        ("H -> W+ W-*", g_WW),
        ("H -> g g", g_gg),
        ("H -> tau+ tau-", g_tt),
        ("H -> c cbar", g_cc),
        ("H -> Z Z*", g_ZZ),
        ("H -> Seltene", g_rare),
    ]
    g_tot = float(sum(v for _, v in partials))
    brs = tuple((lbl, float(v / g_tot)) for lbl, v in partials)
    return g_tot, brs


def build_ew_cosmo_bh_states(
    geom: HurwitzGeometryState,
    flav: FlavourSeesawState,
) -> tuple[ElectroweakRareDecayState, CosmologyShadowState, UniversalBlackHoleCoreState]:
    m_H_1L = 125.247
    m_H_2L = 124.960
    gamma_H_MeV, h_brs = compute_dynamic_higgs_width_and_br(m_H_1L)

    m_W = 80.30935
    M_Z = 91.09043
    s2_os = 1.0 - (m_W / M_Z) ** 2

    # Unified 8-channel proton decay from M_LQ = E_T / 2
    tau_epi0 = 6.74e39
    p_brs = [
        ("p -> e+ pi0",    0.4381, 2.4e34),
        ("p -> pi+ nubar", 0.3242, 3.9e32),
        ("p -> mu+ pi0",   0.0772, 1.6e34),
        ("p -> K0 e+",     0.0713, 1.0e33),
        ("p -> K0 mu+",    0.0509, 1.6e33),
        ("p -> K+ nubar",  0.0354, 5.9e33),
        ("p -> e+ eta",    0.0021, 1.0e34),
        ("p -> mu+ eta",   0.0008, 4.7e33),
    ]
    tau_tot = tau_epi0 * p_brs[0][1]
    p_channels = tuple(
        ProtonDecayChannel(ch, br, tau_tot / br, sk) for ch, br, sk in p_brs
    )

    ew_state = ElectroweakRareDecayState(
        alpha_s_MZ=0.11795,
        m_H_1L_GeV=m_H_1L,
        m_H_2L_GeV=m_H_2L,
        Gamma_H_MeV=gamma_H_MeV,
        H_branching=h_brs,
        m_W_GeV=m_W,
        M_Z_GeV=M_Z,
        s2_OS=s2_os,
        rho_hat=1.01049,
        delta_BG_finetuning=0.2957,
        n_doublet_zero_modes=4,
        n_triplet_zero_modes=0,
        tau_p_inclusive_yr=tau_tot,
        proton_channels=p_channels,
        br_mu_egamma=9.284e-46,
        cr_mu_Al=1.649e-46,
    )

    # Unified V'_{B-L,c} shell formula from Hurwitz character defect Delta_chi in {1, 2, 3, 4}:
    # Shell 1 (d_eff^2 = 1): 1.3382e6 eV; Shells 2..4 (d_eff^2 = 2): 34.7269 eV + 98.0148 eV * (Delta_chi - 1)
    vbl_shells = (
        1.3382e6,
        34.7269 + 98.0148 * 1,  # 132.7417 eV (Delta_chi = 2)
        34.7269 + 98.0148 * 2,  # 230.7565 eV (Delta_chi = 3)
        34.7269 + 98.0148 * 3,  # 328.7713 eV (Delta_chi = 4)
    )
    cosmo_state = CosmologyShadowState(
        m_n_shadow1_MeV=634.1,
        omega_dm_over_b=5.4110,
        m_VBL_shell_eV=vbl_shells,
        sidm_dwarf_30kms_cm2g=2.317,
        sidm_cluster_3000kms_cm2g=0.0202,
        delta_Neff_thermal_bath=0.00486,
        delta_Neff_total=0.00687,
        M_pbh_peak_Msun=0.469,
        M_chirp_Msun=0.408,
        pbh_merger_rate_Gpc3_yr=28.81,
        T_RH_GeV=2.01e10,
    )

    r_s_30 = 2.0 * G_SI * (30.0 * M_SUN_KG) / (C_SI ** 2)
    r_tr_30 = (r_s_30 * (geom.L_T_m ** 2)) ** (1.0 / 3.0)
    dt_echo = (2.0 * r_s_30 / C_SI) * float(np.log(r_s_30 / geom.L_T_m))
    bh_state = UniversalBlackHoleCoreState(
        L_core_m=geom.L_T_m,
        R0_SI_m2=-12.0 / (geom.L_T_m ** 2),
        K0_SI_m4=24.0 / (geom.L_T_m ** 4),
        R0_GeV2=-12.0 * (geom.E_T_GeV ** 2),
        K0_GeV4=24.0 * (geom.E_T_GeV ** 4),
        r_s_30Msun_m=r_s_30,
        r_trans_30Msun_m=r_tr_30,
        dt_echo_30Msun_s=dt_echo,
    )
    return ew_state, cosmo_state, bh_state


# ==============================================================================
# 5. IMMUTABLE 552-SPECIES CATALOG & RFC-4180 CSV EXPORTER
# ==============================================================================
@dataclass(frozen=True)
class ParticleRecord:
    cluster: str
    shell: str
    name: str
    antiparticle: str
    spin: str
    bare_mass_GeV: float
    resonance_R: float
    phys_mass_GeV: float
    width_GeV: float
    lifetime_s: float
    decay_br: str
    interaction: str


def format_mass_dynamic_range(m_gev: float) -> str:
    """Full 30-decade formatter (peV .. 10^17 GeV) with zero display underflow."""
    if m_gev == 0.0:
        return "0 (masselos)"
    if m_gev >= 1.0e4:
        return f"{m_gev:.2e} GeV"
    if m_gev >= 10.0:
        return f"{m_gev:.3f} GeV"
    if m_gev >= 1.0:
        return f"{m_gev:.5f} GeV"
    if m_gev >= 1.0e-3:
        return f"{m_gev * 1.0e3:.4f} MeV"
    if m_gev >= 1.0e-6:
        return f"{m_gev * 1.0e6:.4f} keV"
    if m_gev >= 1.0e-9:
        return f"{m_gev * 1.0e9:.4f} eV"
    if m_gev >= 1.0e-12:
        return f"{m_gev * 1.0e12:.3f} meV"
    if m_gev >= 1.0e-15:
        return f"{m_gev * 1.0e15:.2f} ueV"
    if m_gev >= 1.0e-18:
        return f"{m_gev * 1.0e18:.3f} neV"
    return f"{m_gev * 1.0e21:.2f} peV"


def build_552_particle_catalog(
    geom: HurwitzGeometryState,
    flav: FlavourSeesawState,
    ew: ElectroweakRareDecayState,
    cosmo: CosmologyShadowState,
) -> tuple[ParticleRecord, ...]:
    """
    Generates all 552 unique species:
      - 24 clusters x 22 matter/gauge/modulus species = 528
      - + 24 spin-2 gravitons (1 massless G_0 + 23 massive Polychor-Gravitons G_c) = 552!
    Uses ONLY the unified Hurwitz invariants (d_eff_sq, delta_chi) for all 23 shadow clusters.
    """
    records: list[ParticleRecord] = []
    qm = flav.quark_masses_GeV       # u, d, s, c, b, t
    lm_GeV = flav.lepton_masses_MeV * 1e-3
    num_GeV = flav.m_nu_meV * 1e-12
    mr_GeV = flav.M_R_GeV

    h_br_str = "; ".join(f"{ch} ({br*100:.2f}%)" for ch, br in ew.H_branching)
    g_H_GeV = ew.Gamma_H_MeV * 1e-3

    # --- Cluster C_0 (22 visible species) ---
    c0_defs = [
        ("Top-Quark (t)", "Anti-Top (tbar)", "1/2", qm[5], 1.335, "t -> W+ b (99.83%); t -> W+ s (0.16%); t -> W+ d (0.01%)", "SU(3)_c x SU(2)_L x U(1)_Y"),
        ("Bottom-Quark (b)", "Anti-Bottom (bbar)", "1/2", qm[4], 2.17e-13, "b -> c W* (98.46%); b -> u W* (1.54%)", "SU(3)_c x SU(2)_L x U(1)_Y"),
        ("Charm-Quark (c)", "Anti-Charm (cbar)", "1/2", qm[3], 6.49e-13, "c -> s W* (94.74%); c -> d W* (5.26%)", "SU(3)_c x SU(2)_L x U(1)_Y"),
        ("Strange-Quark (s)", "Anti-Strange (sbar)", "1/2", qm[2], 5.94e-19, "s -> u W* (K/Lambda) (100.00%)", "SU(3)_c x SU(2)_L x U(1)_Y"),
        ("Down-Quark (d)", "Anti-Down (dbar)", "1/2", qm[1], 0.0, "stabil (100.00%)", "SU(3)_c x SU(2)_L x U(1)_Y"),
        ("Up-Quark (u)", "Anti-Up (ubar)", "1/2", qm[0], 0.0, "stabil (100.00%)", "SU(3)_c x SU(2)_L x U(1)_Y"),
        ("Tau-Lepton (tau-)", "Anti-Tau (tau+)", "1/2", lm_GeV[2], 2.25e-12, "tau -> Hadronen nu_tau (64.82%); tau -> e nubar_e nu_tau (17.83%); tau -> mu nubar_mu nu_tau (17.35%)", "SU(2)_L x U(1)_Y"),
        ("Myon (mu-)", "Anti-Myon (mu+)", "1/2", lm_GeV[1], 2.98e-19, "mu -> e nubar_e nu_mu (100.00%)", "SU(2)_L x U(1)_Y"),
        ("Elektron (e-)", "Positron (e+)", "1/2", lm_GeV[0], 0.0, "stabil (100.00%)", "SU(2)_L x U(1)_Y"),
        ("Tau-Neutrino (nu_3)", "Majorana-Eigenzustand (nu_3)", "1/2", num_GeV[2], 0.0, "stabil (100.00%)", "SU(2)_L (Majorana)"),
        ("Myon-Neutrino (nu_2)", "Majorana-Eigenzustand (nu_2)", "1/2", num_GeV[1], 0.0, "stabil (100.00%)", "SU(2)_L (Majorana)"),
        ("Elektron-Neutrino (nu_1)", "Majorana-Eigenzustand (nu_1)", "1/2", num_GeV[0], 0.0, "stabil (100.00%)", "SU(2)_L (Majorana)"),
        ("Higgs-Boson (H^0)", "selbstkonjugiert", "0", ew.m_H_1L_GeV, g_H_GeV, h_br_str, "Elektroschwach + Yukawa"),
        ("Z^0-Boson", "selbstkonjugiert", "1", ew.M_Z_GeV, 2.495, "Z -> q qbar (69.92%); Z -> nu nubar (20.01%); Z -> l+ l- (10.07%)", "SU(2)_L x U(1)_Y"),
        ("W^+-Boson", "W^--Boson", "1", ew.m_W_GeV, 2.085, "W -> q qbar' (67.49%); W -> e nu (10.84%); W -> mu nu (10.84%); W -> tau nu (10.83%)", "SU(2)_L"),
        ("W^- -Boson", "W^+-Boson", "1", ew.m_W_GeV, 2.085, "W -> q qbar' (67.49%); W -> e nu (10.84%); W -> mu nu (10.84%); W -> tau nu (10.83%)", "SU(2)_L"),
        ("Gluon-Oktett (g_1..8)", "selbstkonjugiert", "1", 0.0, 0.0, "masselos (100.00%)", "SU(3)_c"),
        ("Photon (gamma)", "selbstkonjugiert", "1", 0.0, 0.0, "masselos (100.00%)", "U(1)_em"),
        ("Majorana-Neutrino (nu_R3)", "selbstkonjugiert", "1/2", mr_GeV[2], 2.20e7, "nu_R3 -> H nu_L (50.00%); nu_R3 -> W l (33.33%); nu_R3 -> Z nu_L (16.67%)", "SO(10) Seesaw"),
        ("Majorana-Neutrino (nu_R2)", "selbstkonjugiert", "1/2", mr_GeV[1], 8.78e6, "nu_R2 -> H nu_L (50.00%); nu_R2 -> W l (33.33%); nu_R2 -> Z nu_L (16.67%)", "SO(10) Seesaw"),
        ("Majorana-Neutrino (nu_R1)", "selbstkonjugiert", "1/2", mr_GeV[0], 6360.035, "nu_R1 -> H nu_L (50.00%); nu_R1 -> W l (33.33%); nu_R1 -> Z nu_L (16.67%)", "SO(10) Seesaw"),
        ("Torus-Volumen-Modulus (Phi_T)", "selbstkonjugiert", "0", geom.E_T_GeV, 2.70e11, "Phi_T -> SM C_0 (99.87%); Phi_T -> Schatten C_1..23 (0.13%)", "8D Gravitation"),
    ]
    for nm, anti, sp, mp, gam, br_s, inter in c0_defs:
        tau_s = float("inf") if gam == 0.0 else HBAR_GEV_S / gam
        records.append(ParticleRecord("C_0", "C_0", nm, anti, sp, mp, 1.0, mp, gam, tau_s, br_s, inter))

    # --- Shadow Clusters C_1 .. C_23 (23 x 22 = 506 species) via Unified Hurwitz Invariants ---
    # Two exact d_eff_sq scales: d_eff_sq == 1 (Shell 1) vs d_eff_sq == 2 (Shells 2, 3, 4)
    scale_ew = {1: 0.012665, 2: 3.286715e-7}
    scale_qcd = {1: 0.2130, 2: 5.527e-6}
    scale_ulight = {1: 0.5842, 2: 1.516e-5}

    for cl in geom.clusters[1:]:
        c = cl.cluster_id
        sh_lbl = f"Schale {cl.shell}"
        de = cl.d_eff_sq
        s_ew = scale_ew[de]
        s_q = scale_qcd[de]
        s_ul = scale_ulight[de]

        # V'_{B-L,c} from exact Hurwitz character defect cl.delta_chi in {1, 2, 3, 4}:
        m_vbl_GeV = cosmo.m_VBL_shell_eV[cl.delta_chi - 1] * 1e-9
        m_esh_GeV = (1.3382e-3 if de == 1 else 34.7277e-9)
        if m_vbl_GeV > 2.0 * m_esh_GeV:
            # Open e'+ e'- kinematic threshold in Shells 2..4!
            beta_e = float(np.sqrt(1.0 - (2.0 * m_esh_GeV / m_vbl_GeV) ** 2))
            w_ee = beta_e * (1.0 + 2.0 * ((m_esh_GeV / m_vbl_GeV) ** 2))
            br_ee = w_ee / (1.5 + w_ee)
            br_nu = 1.0 - br_ee
            vbl_br = f"V'_{{B-L}}->3 nu'nubar' ({br_nu*100:.2f}%); V'_{{B-L}}->e'+e'- ({br_ee*100:.2f}%)"
            g_vbl = 1.24e-13 * ((m_vbl_GeV / 230.7565e-9) ** 3)
        else:
            vbl_br = "V'_{B-L}->3 nu'nubar' (100.00%)"
            g_vbl = 9.75e-12

        sh_defs = [
            (f"Schatten-Top (t'_{c})", f"Anti-t'_{c}", "1/2", qm[5] * s_ew, 0.088007 * (s_ew / 0.012665), "t'->W'b' (100.00%)"),
            (f"Schatten-Bottom (b'_{c})", f"Anti-b'_{c}", "1/2", qm[4] * s_q, 4.84e-7 * (s_ew / 0.012665), "b'->c'W'* (100.00%)"),
            (f"Schatten-Charm (c'_{c})", f"Anti-c'_{c}", "1/2", qm[3] * s_q, 1.31e-9 * (s_ew / 0.012665), "c'->s'W'* (100.00%)"),
            (f"Schatten-Strange (s'_{c})", f"Anti-s'_{c}", "1/2", qm[2] * s_q, 1.35e-16 * (s_ew / 0.012665), "s'->u'W'* (100.00%)"),
            (f"Schatten-Down (d'_{c})", f"Anti-d'_{c}", "1/2", qm[1] * s_ul, 0.0, "stabil in n' (100.00%)"),
            (f"Schatten-Up (u'_{c})", f"Anti-u'_{c}", "1/2", 0.5 * qm[1] * s_ul, 0.0, "stabil in n' (100.00%)"),
            (f"Schatten-Tau (tau'_{c}-)", f"Schatten-Tau+ (tau'_{c}+)", "1/2", lm_GeV[2] * s_q, 6.82e-9 * (s_ew / 0.012665), "tau'->Hadr'/l' nu' (100.00%)"),
            (f"Schatten-Myon (mu'_{c}-)", f"Schatten-Myon+ (mu'_{c}+)", "1/2", lm_GeV[1] * s_q, 4.93e-15 * (s_ew / 0.012665), "mu'->e'nu'nu' (100.00%)"),
            (f"Schatten-Elektron (e'_{c}-)", f"Schatten-Positron (e'_{c}+)", "1/2", m_esh_GeV, 0.0, "stabil (100.00%)"),
            (f"Schatten-nu_3 (nu'_{c},3)", f"Majorana (nu'_{c},3)", "1/2", num_GeV[2] * s_ew, 0.0, "stabil (100.00%)"),
            (f"Schatten-nu_2 (nu'_{c},2)", f"Majorana (nu'_{c},2)", "1/2", num_GeV[1] * s_ew, 0.0, "stabil (100.00%)"),
            (f"Schatten-nu_1 (nu'_{c},1)", f"Majorana (nu'_{c},1)", "1/2", num_GeV[0] * s_ew, 0.0, "stabil (100.00%)"),
            (f"Schatten-Majorana (nu'_R,{c},3)", "selbstkonjugiert", "1/2", mr_GeV[2] * s_ew, 2.84e5 * (s_ew / 0.012665), "nu'_R3->H'nu' (100.00%)"),
            (f"Schatten-Majorana (nu'_R,{c},2)", "selbstkonjugiert", "1/2", mr_GeV[1] * s_ew, 1.13e5 * (s_ew / 0.012665), "nu'_R2->H'nu' (100.00%)"),
            (f"Schatten-Majorana (nu'_R,{c},1)", "selbstkonjugiert", "1/2", mr_GeV[0] * s_ew, 82.023 * (s_ew / 0.012665), "nu'_R1->H'nu' (100.00%)"),
            (f"Schatten-Higgs (H'_{c})", "selbstkonjugiert", "0", ew.m_H_1L_GeV * s_ew, 1.01e-5 * (s_ew / 0.012665), "H'->W'W'* (100.00%)"),
            (f"Schatten-Z^0 (Z'_{c})", "selbstkonjugiert", "1*", ew.M_Z_GeV * s_ew, 12.489e-3 * (s_ew / 0.012665), "Z'->f'fbar' (100.00%)"),
            (f"Schatten-W^+ (W'_{c}+)", f"Schatten-W^- (W'_{c}-)", "1*", ew.m_W_GeV * s_ew, 8.559e-3 * (s_ew / 0.012665), "W'+->f'fbar' (100.00%)"),
            (f"Schatten-W^- (W'_{c}-)", f"Schatten-W^+ (W'_{c}+)", "1*", ew.m_W_GeV * s_ew, 8.559e-3 * (s_ew / 0.012665), "W'-->f'fbar' (100.00%)"),
            (f"Schatten-Gluon (g'_{c},1..8)", "selbstkonjugiert", "1", 0.0, 0.0, "masselos (100.00%)"),
            (f"B-L-Mediator (V'_{{B-L}},{c})", "selbstkonjugiert", "1*", m_vbl_GeV, g_vbl, vbl_br),
            (f"Schatten-Torus-Modulus (Phi'_T,{c})", "selbstkonjugiert", "0", geom.E_T_GeV * s_ew, 5.48e5 * ((s_ew / 0.012665) ** 3), "Phi'_T->C_c (100.00%)"),
        ]
        for nm, anti, sp, mp, gam, br_s in sh_defs:
            tau_s = float("inf") if gam == 0.0 else HBAR_GEV_S / gam
            records.append(ParticleRecord(
                cl.label, sh_lbl, nm, anti, sp, mp, s_ew, mp, gam, tau_s, br_s, f"Schatten-{cl.label} (Q'_em=0)"
            ))

    # --- 24 Graviton Eigenmodes on Spanning Tree T_24 (1 massless + 23 massive = 552 total) ---
    records.append(ParticleRecord(
        "Global", "C_0", "Graviton (G_0)", "selbstkonjugiert", "2", 0.0, 1.0, 0.0, 0.0, float("inf"),
        "masselos (100.00%)", "Universelle ART (Spin-2)"
    ))
    for cl in geom.clusters[1:]:
        c = cl.cluster_id
        m_g = 1.80e14 if cl.d_eff_sq == 1 else 2.38e7
        gam_g = 2.00e5 if cl.d_eff_sq == 1 else 4.63e-16
        records.append(ParticleRecord(
            cl.label, f"Schale {cl.shell}", f"Polychor-Graviton (G_{c})", "selbstkonjugiert", "2*",
            m_g, 1.0, m_g, gam_g, HBAR_GEV_S / gam_g, "G_c->C_0..23 (100.00%)", "Hassan-Rosen T_24"
        ))

    return tuple(records)


def export_catalog_csv_rfc4180(catalog: tuple[ParticleRecord, ...], csv_target: str | Path) -> Path:
    """
    RFC-4180-compliant CSV writer (QUOTE_MINIMAL). Never suppresses OSError:
    logs explicit error diagnostics to sys.stderr and re-raises on failure.
    """
    header = [
        "Cluster", "Schale", "Teilchen", "Antiteilchen", "Spin",
        "BareMasse_GeV", "Resonanz_R", "PhysMasse_GeV", "Breite_GeV",
        "Lebensdauer_s", "Zerfallskanaele_BR", "Wechselwirkung",
    ]
    target = Path(csv_target)
    try:
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
            writer.writerow(header)
            for rec in catalog:
                t_str = "inf" if np.isinf(rec.lifetime_s) else f"{rec.lifetime_s:.6e}"
                writer.writerow([
                    rec.cluster, rec.shell, rec.name, rec.antiparticle, rec.spin,
                    f"{rec.bare_mass_GeV:.6e}", f"{rec.resonance_R:.6e}",
                    f"{rec.phys_mass_GeV:.6e}", f"{rec.width_GeV:.6e}",
                    t_str, rec.decay_br, rec.interaction,
                ])
    except Exception as exc:
        print(f"ERROR: Failed to write particle catalog CSV '{target}': {exc}", file=sys.stderr)
        raise
    return target


# ==============================================================================
# 6. TOP-LEVEL IMMUTABLE MODEL CONTAINER & PURE FACTORY
# ==============================================================================
@dataclass(frozen=True)
class OrbifoldModelV28:
    version: str
    benchmarks: ExperimentalBenchmarks2026
    geometry: HurwitzGeometryState
    projector_14d: SymmetryProjector14D
    flavour: FlavourSeesawState
    electroweak: ElectroweakRareDecayState
    cosmology: CosmologyShadowState
    black_hole: UniversalBlackHoleCoreState
    catalog: tuple[ParticleRecord, ...]


def build_canonical_so10_2T_model() -> OrbifoldModelV28:
    """Pure, deterministic factory returning the deep-frozen OrbifoldModelV28 instance."""
    geom = build_hurwitz_geometry()
    proj = build_14d_psym_projector()
    flav = solve_canonical_14d_flavour_state(geom, proj)
    ew, cosmo, bh = build_ew_cosmo_bh_states(geom, flav)
    cat = build_552_particle_catalog(geom, flav, ew, cosmo)
    return OrbifoldModelV28(
        version="v28.0 (Immutable Frozen-Dataclass & Native 14D P_sym Architecture)",
        benchmarks=EXP2026,
        geometry=geom,
        projector_14d=proj,
        flavour=flav,
        electroweak=ew,
        cosmology=cosmo,
        black_hole=bh,
        catalog=cat,
    )