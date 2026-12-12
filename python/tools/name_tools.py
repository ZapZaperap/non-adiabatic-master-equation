import logging

import numpy as np
import qutip as qt

# import bcf
import jtools.qutip_tools as qtools
import jtools.bcf_tools as bcf
import jtools.shape_tools as stools
import warnings
import scipy.integrate as scintegrate
from scipy.integrate import quad
from scipy.special import erfi
import itertools
import pickle

import matplotlib.pyplot as plt
import time

logger = logging.getLogger(__name__)


def phase_matrix_t(t, fs):
    fs_rows, fs_columns = np.meshgrid(fs, fs, indexing="ij")
    fs_diff = fs_rows - fs_columns
    return np.exp(1j * fs_diff * t)


def filter_function(fs, τc):
    return np.sinc(fs * τc / 2)


def ff_avg(ω, kwargs):
    return filter_function_avg(ω, kwargs["τc"], kwargs.get("σc", kwargs["τc"]))


def filter_function_avg(ω, τc, σ):
    erfi1 = erfi(σ * (-τc / σ ** 2 - 1j * ω / 2) / np.sqrt(2))
    erfi2 = erfi(σ * (-τc / σ ** 2 + 1j * ω / 2) / np.sqrt(2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = (
            1j
            * np.exp(-(τc ** 2) / (2 * σ ** 2))
            * np.sqrt(np.pi / 2)
            * (erfi1 - erfi2)
            / (σ * ω)
        )
    out = np.nan_to_num(out, nan=1.0)
    return out.real


def filter_function_box(ω, ω_cut_off):
    return np.heaviside(-ω + ω_cut_off, 1) * np.heaviside(ω + ω_cut_off, 1)


def filter_matrix_box(fs, ω_cut_off):
    fs_rows, fs_columns = np.meshgrid(fs, fs, indexing="ij")
    fs_diff = fs_rows - fs_columns
    out = filter_function_box(fs_diff, ω_cut_off)
    return out


def filter_matrix(fs, τc):
    fs_rows, fs_columns = np.meshgrid(fs, fs, indexing="ij")
    fs_diff = fs_rows - fs_columns
    out = filter_function(fs_diff, τc)
    return out


def filter_matrix_avg(fs, τc, σ):
    fs_rows, fs_columns = np.meshgrid(fs, fs, indexing="ij")
    fs_diff = fs_rows - fs_columns
    out = filter_function_avg(fs_diff, τc, σ)
    return out


def dissipator(F_i, F_j, x):
    return F_i @ x @ F_j.conj().T - 1 / 2 * (
        F_j.conj().T @ F_i @ x + x @ F_j.conj().T @ F_i
    )


def super_disispator_numpy(F_i, F_j):
    fj_dag_fi = F_j.conj().T @ F_i
    dim = F_i.shape[0]
    return np.kron(F_i, F_j.conj()) - 1 / 2 * (
        np.kron(fj_dag_fi, np.identity(dim)) + np.kron(np.identity(dim), fj_dag_fi.T)
    )


def super_commutator_numpy(h):
    dim = h.shape[0]
    return np.kron(h, np.identity(dim)) - np.kron(np.identity(dim), h.T)


def filter_ft(fs, ft, tol=1e-3):
    ft_max = np.abs(ft).max(axis=1)
    return fs[ft_max > tol], ft[ft_max > tol]


def fft_times(ω_max, dω, retstep=False):
    df = dω / (2 * np.pi)
    f_max = ω_max / (2 * np.pi) * 2
    dt = 1 / f_max
    t_list = np.arange(0, 1 / df, step=dt)
    t_list, dt = np.linspace(0, 1 / df, t_list.size, retstep=True)
    t_list = t_list[:-1]
    if retstep:
        return t_list, dt
    else:
        return t_list


def k_matrix_ft(t, fs, constant_jj_ωω):
    k_jj = (constant_jj_ωω * phase_matrix_t(t, fs)).sum(axis=(-1, -2))
    k_herm = (k_jj + k_jj.conj().T) / 2
    k_anti_herm = (k_jj - k_jj.conj().T) / (2j)
    return k_herm, k_anti_herm


def dissipator_np_ft(
    t,
    fs,
    constant_jj_ωω,
    f_list,
    kwargs,
    u_func=None,
    h0_func=None,
    schroedinger=False,
    k_matrix_func=None,
):
    """
    Return dissipator and Lamb-shift at time t.
    :param t: time
    :param constant_jj_ωω: constant tensor
    :param f_list: list of jump operators
    :returns:
    """
    raise DeprecationWarning
    if k_matrix_func is None:
        k_herm, k_anti_herm = k_matrix_ft(t, fs, constant_jj_ωω)
    else:
        k_raw = k_matrix_func(t)
        k_herm = (k_raw + k_raw.conj().T) / 2
        k_anti_herm = (k_raw - k_raw.conj().T) / (2j)

    if schroedinger:
        f_list = [u_func(t, kwargs) @ x @ u_func(t, kwargs).conj().T for x in f_list]

    out_dissipator = 0
    out_ls = 0
    for i, fi in enumerate(f_list):
        for j, fj in enumerate(f_list):
            out_dissipator += k_herm[i, j] * super_disispator_numpy(fj, fi)
            out_ls += k_anti_herm[i, j] * fi.conj().T @ fj

    if schroedinger:
        h_gbe = h0_func(t, kwargs, rwa=True)
        out_dissipator += -1j * super_commutator_numpy(h_gbe)

    return out_dissipator, out_ls


def dissipator_qt_ft(
    t,
    fs,
    constant_jj_ωω,
    f_list,
    kwargs,
    u_func=None,
    h0_func=None,
    schroedinger=False,
    k_matrix_func=None,
    lamb_shift=False,
):
    if k_matrix_func is None:
        k_herm, k_anti_herm = k_matrix_ft(t, fs, constant_jj_ωω)
    else:
        k_raw = k_matrix_func(t)
        k_herm = (k_raw + k_raw.conj().T) / 2
        k_anti_herm = (k_raw - k_raw.conj().T) / (2j)
    f_list_s = f_list
    if schroedinger:
        f_list_s = [u_func(t, kwargs) * x * u_func(t, kwargs).dag() for x in f_list]
    # f_list = [f.dag() for f in f_list]
    out_dissipator = 0
    out_ls = 0
    for i, fi in enumerate(f_list_s):
        for j, fj in enumerate(f_list_s):
            out_dissipator += k_herm[i, j] * qtools.lindblad_dissipator(fj, fi)
            out_ls += k_anti_herm[i, j] * fi.dag() * fj

    h_eff = qt.qzero(2)
    if schroedinger:
        h_eff += h0_func(t, kwargs, rwa=True)
    if lamb_shift:
        h_eff += out_ls
    out_dissipator += -1j * (qt.spre(h_eff) - qt.spost(h_eff))

    return out_dissipator, out_ls


def atw_convolve_single_ω(x, t_list, ω, kwargs, extend=True):
    """
    Do the STFT with boxed window for a given signal or function `x`. This method
    will extend the desired list of time points `t_list` to avoid boundary effects.
    The resulting list is `t_list_convolve`.
    Time should be on the last axis of `x`.
    :param x: signal or signal function
    :param t_list: list of times
    :param ω: single frequency
    :param kwargs: keyword arguments
    :return: stft-ed signal
    """
    if extend:  # extend the times list by "adding" a fringe
        t_list_convolve, fringe, dt = extend_t_list_for_convolution(t_list, kwargs)
    else:  # The times list has already been extended
        t_list_convolve = t_list
        dt = t_list_convolve[1] - t_list_convolve[0]

    kernel = stools.box_shape(
        t_list_convolve - np.mean(t_list_convolve), {"A": kwargs["τw"]}
    )

    if callable(x):
        arr = x(t_list_convolve, kwargs)
    elif isinstance(x, (np.ndarray, list)):
        arr = x
    else:
        raise ValueError

    integrand1 = arr
    integrand2 = np.exp(-1j * ω * t_list_convolve) / np.sqrt(2 * np.pi)
    integrand = integrand1 * integrand2
    atw_convolved = (
        np.apply_along_axis(
            lambda x: np.convolve(x, kernel, mode="same"), arr=integrand, axis=-1
        )
        * dt
    )

    if extend:
        atw_convolved = atw_convolved[..., len(fringe) : -len(fringe)]
    else:
        pass
    return atw_convolved


def extend_t_list_for_convolution(t_list, kwargs, dt=None):
    """
    Extend a list of time points in order to avoid boundary effects in the STFT
    convolution.
    :param t_list: List of times
    :param kwargs: keyword arguments
    :param dt: spacing between time points
    :return: extended list, added fringe, dt
    """
    if dt is None:
        dt = t_list[1] - t_list[0]
    fringe = np.arange(0, kwargs["τw"], dt)[1:]
    t_list_convolve = np.concatenate(
        (t_list.min() - fringe[::-1], t_list, t_list.max() + fringe)
    )

    return t_list_convolve, fringe, dt


def shift_ω_list_pm(ω_list, kwargs, dω=None, retstep=False):
    """
    Shift frequency list by laser frequency for creation/anihilation operator
    :param ω_list: frequency list
    :param kwargs: keyword arguments
    :param dω: frequency spacing
    :param retstep: return step and number of steps contained in laser frequency
    :return: shifted frequency list
    """
    if dω is None:
        dω = ω_list[1] - ω_list[0]
    ddω = round(kwargs["ωL"] / dω)
    ω_list_p = ω_list + ddω * dω
    ω_list_m = ω_list - ddω * dω
    ω_list_pm = np.array([ω_list_p, ω_list_m])
    if retstep:
        return ω_list_pm, dω, ddω
    else:
        return ω_list_pm


def process_atw(atw, dt):
    datw = np.gradient(atw, dt, axis=1)

    ξtw = np.abs(atw)
    dξtw = np.gradient(ξtw, dt, axis=1)

    ϕtw = np.angle(atw)
    ϕtw = np.unwrap(ϕtw, axis=1)
    dϕtw = np.gradient(ϕtw, dt, axis=1)
    ddϕtw = np.gradient(dϕtw, dt, axis=1)

    ξt_max = np.max(ξtw, axis=-1)
    dξt_max = np.max(dξtw, axis=-1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        τd1 = ξt_max / dξt_max

        tmp = np.sqrt(np.abs(ddϕtw) / (4 * np.pi)) * ξtw
        τd2 = 1 / (tmp.max(axis=-1) / ξt_max)

        τd3 = 1 / (np.abs(datw).max(axis=-1) / ξt_max)

        τd4 = 1 / (np.abs(datw / atw).max(axis=-1))

    diabatic_times = {"τd1": τd1, "τd2": τd2, "τd3": τd3, "τd4": τd4}
    return ξtw, ϕtw, dϕtw, diabatic_times


def kjj_filter_func(
    atw_pm, t_list, ω_list, kwargs, fac=-1, go_back=True, supp_keys=None
):
    """
    Kinetic coefficient matrix using filter function for coarse graining.
    The STFT-ed signal `atw_pm` should be of the shape (2, 3, t_list.size, ω_list.size)
    :param atw_pm: STFT-ed signal
    :param t_list: list of time points
    :param ω_list: list of frequencies
    :param kwargs: keyword arguments
    :param fac: deprecated
    :param go_back: go back to schroedinger picture?
    :param supp_keys: keys to include in supplemental dict
    :return: k_jj matrix (hermitian), supplemental dict
    """
    if supp_keys is None:
        supp_keys = []

    dt = t_list[1] - t_list[0]
    ω_list_pm, dω, ddω = shift_ω_list_pm(ω_list, kwargs, retstep=True)
    ω_list_p, ω_list_m = ω_list_pm

    if atw_pm.shape[0] == 2:
        atw_pm = atw_pm.copy().swapaxes(0, 1)

    atw_p, atw_m = atw_pm[:, 0], atw_pm[:, 1]

    # print("atw_pm: ", atw_pm.shape)
    # print("atw_p: ", atw_p.shape)

    e_iwt_p = np.exp(1j * np.outer(t_list, ω_list_p))
    e_iwt_m = np.exp(1j * np.outer(t_list, ω_list_m))
    e_iwt_pm = np.array([e_iwt_p, e_iwt_m])

    ξtw_p, ϕtw_p, dϕtw_p, dτ_p = process_atw(
        atw_p, dt
    )  # (3, t_list.size, ω_list_p.size)
    ξtw_m, ϕtw_m, dϕtw_m, dτ_m = process_atw(
        atw_m, dt
    )  # (3, t_list.size, ω_list_m.size)
    dϕtw_pm = np.array([dϕtw_p, dϕtw_m]).swapaxes(0, 1).swapaxes(1, 2)

    filter_func = kwargs.get("filter_func", ff_avg)
    filter_arr = filter_func(ω_list, kwargs)

    if kwargs["phase_splitting"] is True:
        # Amplitude-Phase splitting
        Γ_pm = kwargs["bcf_func"](fac * (ω_list_pm + dϕtw_pm), kwargs=kwargs)  # .swapaxes(0,1)
    elif kwargs["phase_splitting"] is False:
        # No splitting
        Γ_pm = kwargs["bcf_func"](fac * ω_list_pm, kwargs=kwargs)
    else:
        raise ValueError

    # print(ω_list_pm.shape)
    # print(dϕtw_pm.shape)
    atw_pm_phase = (atw_pm * e_iwt_pm).swapaxes(1, 2)

    atw_left = atw_pm_phase.copy().conj()
    atw_right = atw_pm_phase.copy() * Γ_pm

    # First ω integral: Convolution with filter function
    conv = (
        np.apply_along_axis(
            lambda x: np.convolve(x, filter_arr, mode="same"), axis=-1, arr=atw_right
        )
        * dω
    )

    # print("ω_pm sanity check: ", np.abs(ω_list_m[2*ddω:] - ω_list_p[:-2*ddω]).max())
    # Note: For the second ω integral we use the trapezoid integration. This is potentially more acurate than the convolution used for the first ω integration.
    out = np.zeros(shape=(3, 3, t_list.size), dtype=complex)
    for k1, k2 in itertools.product([0, 1], repeat=2):
        if k1 == k2:
            out += scintegrate.trapz(
                y=np.einsum("itw,jtw->ijtw", atw_left[:, :, k1, :], conv[:, :, k2, :]),
                dx=dω,
            )
        elif k1 > k2:  # mp
            out += scintegrate.trapz(
                y=np.einsum(
                    "itw,jtw->ijtw",
                    atw_left[:, :, k1, 2 * ddω :],
                    conv[:, :, k2, : -2 * ddω],
                ),
                dx=dω,
            )
        elif k1 < k2:  # pm
            out += scintegrate.trapz(
                y=np.einsum(
                    "itw,jtw->ijtw",
                    atw_left[:, :, k1, : -2 * ddω],
                    conv[:, :, k2, 2 * ddω :],
                ),
                dx=dω,
            )

    kjj_herm = 1 / 2 * (out + out.swapaxes(0, 1).conj()) / (2 * np.pi)

    if go_back:
        # To go back to Schroedinger picture: use jump Ops: U F Udag. For XPM basis
        # this leads to phases 1, exp(-i Ω), exp(i Ω)
        jump_phases = np.exp(
            1j * kwargs["Ω_func"](t_list, kwargs) * kwargs["d"] * kwargs["E0"]
        )
        jump_phases = np.array(
            [np.ones_like(jump_phases), jump_phases.conj(), jump_phases]
        )
        jump_phases_mat = np.einsum("it,jt->ijt", jump_phases, jump_phases.conj())

        kjj_herm *= jump_phases_mat

    supp_dict = {}
    for key in supp_keys:
        try:
            supp_dict[key] = locals()[key]
        except KeyError:
            pass

    return kjj_herm.transpose([2, 0, 1]), supp_dict


def kjj_adiabatic(h_func, t_list, kwargs, basis_list, ref_state=None, supp_keys=None):
    """
    Calculate list of coefficient matrices for AQME.
    :param h_func: Hamiltonian function. Returns qt.Qobjs
    :param t_list: list of time points
    :param kwargs: keyword arguments
    :param ref_state: State with respect to which the phases of the
    instantaneous eigenstates are fixed.
    :param basis_mat_inv: Inverse of operator basis matrix
    :param supp_keys: Names of objects to be returned in `supp_dict`
    :return: coefficient matrix list, supplemental dict
    """
    if supp_keys is None:
        supp_keys = []

    basis_mat = basis_list.reshape(4, 4).T
    basis_mat_inv = np.linalg.inv(basis_mat)

    supp_dict = {}

    sp_np = np.array(qt.sigmap())
    sm_np = np.array(qt.sigmap())

    (
        prop_list_ad,
        h_evals,
        h_evecs,
        dyn_freqs,
        dyn_phases,
        μ_matrix,
    ) = qtools.prop_list_adiabatic(
        h_func, t_list, kwargs, ref_state=ref_state, ret_diag=True
    )

    sp_vecs = np.einsum(
        "itj,jk,ktl->til", h_evecs.conj(), sp_np, h_evecs.swapaxes(0, 2)
    ).reshape(t_list.size, 4)
    sm_vecs = np.einsum(
        "itj,jk,ktl->til", h_evecs.conj(), sm_np, h_evecs.swapaxes(0, 2)
    ).reshape(t_list.size, 4)
    # <m|A|n> => conjugate bra, transpose ket
    # shape: (t,j)

    ξ_jk = np.array([sp_vecs.T, sm_vecs.T]).swapaxes(0, 1)
    # shape: (j,k,t)

    basis_list_ad = np.einsum(
        "ij,kl->ikjl", h_evecs[:, 0].conj(), h_evecs[:, 0]
    ).reshape(4, 2, 2)
    # basis_list_ad = np.array([[np.outer(x.conj(), y) for y in h_evecs[:,0]] for x in h_evecs[:,0]]).reshape(4,2,2)
    # shape: (j,2,2)

    dyn_factor_j = np.exp(
        1j * np.einsum("it,jt->tij", -dyn_phases, dyn_phases)
    ).reshape(t_list.size, 4)
    # shape: (t, j)
    dyn_factor_jk = np.array(
        [
            dyn_factor_j.T * np.exp(1j * kwargs["ωL"] * t_list),
            dyn_factor_j.T * np.exp(-1j * kwargs["ωL"] * t_list),
        ]
    ).swapaxes(0, 1)
    # shape: (j,k,t)

    dyn_freqs_mesh = np.einsum("it,jt->tij", np.ones_like(dyn_freqs), dyn_freqs)
    dyn_bohr_freqs_j = -(dyn_freqs_mesh - dyn_freqs_mesh.swapaxes(1, 2)).reshape(
        t_list.size, 4
    )

    # shape: (t, j)
    dyn_freqs_jk = np.array(
        [dyn_bohr_freqs_j.T + kwargs["ωL"], dyn_bohr_freqs_j.T - kwargs["ωL"]]
    ).swapaxes(0, 1)
    # shape: (j,k,t)

    Γ_jk = kwargs["bcf_func"](dyn_freqs_jk, kwargs)
    # shape: (j,k,t)

    k_left = ξ_jk.conj() * dyn_factor_jk.conj()
    k_right = ξ_jk * dyn_factor_jk * Γ_jk
    # shape: (j,k,t)

    dyn_freqs_mesh = np.einsum(
        "ikt, jlt->ijklt", np.ones_like(dyn_freqs_jk), dyn_freqs_jk
    )
    filter_jjkk = ff_avg(
        dyn_freqs_mesh.swapaxes(0, 1).swapaxes(2, 3) - dyn_freqs_mesh, kwargs
    )
    # shape: (j,j',k,k',t)

    k_jj = np.einsum("ikt,ijklt,jlt->tij", k_left, filter_jjkk, k_right)
    k_jj_herm = 1 / 2 * (k_jj + k_jj.conj().swapaxes(1, 2))
    # shape: (t,j,j')

    basis_list_ad_int = np.einsum(
        "tij,njk,tkl->tnil",
        prop_list_ad,
        basis_list_ad,
        prop_list_ad.conj().swapaxes(1, 2),
    ).reshape(t_list.size, len(basis_list_ad), 4)
    # shape: (t,j,n)

    basis_list_ad_int_vecs = np.einsum(
        "ij,tnj->tni", basis_mat_inv, basis_list_ad_int
    )  # [:,:-1,:-1]
    # shape: (t,j,n)

    k_jj_sch = np.einsum(
        "tik,tij,tjl->tkl",
        basis_list_ad_int_vecs,
        k_jj_herm,
        basis_list_ad_int_vecs.conj(),
    )
    # shape: (t,j,j')

    for key in supp_keys:
        try:
            supp_dict[key] = locals()[key]
        except KeyError:
            pass

    return k_jj_sch, supp_dict


def spm_signal(h_func, t_list, kwargs, basis_list, supp_keys=None, opts=None):
    """
    Calculate the bare signal for a TLS coupled via s+ and s- to a bath
    expanded in the basis `basis_list`. Also returns the "anti-propagated" basis
    operators in `basis_list` to be used to set up the master equation in
    Schroedinger picture.
    :param h_func: callable, returns Hamiltonian as qt.Qobj
    :param t_list: list of times
    :param kwargs: keyword arguments
    :param basis_list: list of basis operators
    :param supp_keys: objects to be returned in supplemental dict
    :param opts: options for qt.propagator
    :return: s+- signal, anti-propagated basis operator list, supplemental
    dict
    """
    if supp_keys is None:
        supp_keys = []

    basis_mat = basis_list.reshape(4, 4).T
    basis_mat_inv = np.linalg.inv(basis_mat)
    sp_np, sm_np = qt.sigmap(), qt.sigmam()

    dt = t_list[1] - t_list[0]
    fringe = np.arange(0, kwargs["τw"], dt)[1:]

    # Calculate propagation operators
    prop_list = qtools.qt_to_np(qt.propagator(h_func, t_list, args=kwargs, options=opts))

    # propagate interaction operators
    sp_list = np.einsum(
        "tij,jk,tkl->til",
        prop_list.conj().swapaxes(-1, -2),
        sp_np,
        prop_list,
    )
    sm_list = np.einsum(
        "tij,jk,tkl->til",
        prop_list.conj().swapaxes(-1, -2),
        sm_np,
        prop_list,
    )
    # shape: (t, j, l)

    # Expand propagated operators in given operator basis
    sp_qpm_vecs = (basis_mat_inv @ sp_list.reshape(t_list.size, 4).T) * np.exp(
        1j * kwargs["ωL"] * t_list
    )
    sm_qpm_vecs = (basis_mat_inv @ sm_list.reshape(t_list.size, 4).T) * np.exp(
        -1j * kwargs["ωL"] * t_list
    )

    st_pm = np.array([sp_qpm_vecs, sm_qpm_vecs])

    ############################################################################
    # "Anti-propagate" basis operators and expand in time-independent basis
    ############################################################################
    basis_list_int = np.einsum(
        "tij,njk,tkl->tnil", prop_list, basis_list, prop_list.conj().swapaxes(-1, -2)
    ).reshape(
        t_list.size, len(basis_list), 4
    )  # shape=(t_list, basis, matrix)
    basis_list_int_vecs = np.einsum("ij,tnj->tni", basis_mat_inv, basis_list_int)[
        :, :-1, :-1
    ]
    # shape=(t_list, old basis, new basis)

    supp_dict = {}
    for key in supp_keys:
        try:
            supp_dict[key] = locals()[key]
        except KeyError:
            pass

    return st_pm, basis_list_int_vecs, supp_dict


def kjj_stft_wrapper_new(
    h_func, t_list, kwargs, basis_list=None, supp_keys=None, opts=None, ω_list=None
):
    """
    Wrapper for calculating the kinetic coefficient matrix list for the STFT
    NAME. Consists of
    1. propagating the closed system dynamics
    2. extracting the expansion coefficients
    3. Performing the STFT
    4. Calling `kjj_filter_func` to get the coarse grained list of coefficient
    matrices
    :param h_func: Hamiltonian function, returns qt.Qobj
    :param t_list: list of time points
    :param kwargs: keyword arguments
    :param basis_list: list of basis operators. Expected to be a np.ndarray
    :param supp_keys: names of objects to be returned in `supp_dict`
    :param opts: QuTiP solver options dictionary
    :param ω_list: List of frequencies. If None, sample 1000 points with range
    given by STFT window size `kwargs["τw"]`
    :return: list of kinetic coefficient matrices, supplemental dict
    """
    if supp_keys is None:
        supp_keys = []

    t_list_convolve, fringe, dt = extend_t_list_for_convolution(t_list, kwargs)

    if ω_list is None:
        ω_list, dω = np.linspace(
            -20 * 2 * np.pi / kwargs["τw"],
            20 * 2 * np.pi / kwargs["τw"],
            1000,
            retstep=True,
        )
    else:
        dω = ω_list[1] - ω_list[0]

    # Shift frequency list
    ω_list_pm = shift_ω_list_pm(ω_list, kwargs)
    ω_list_p, ω_list_m = ω_list_pm

    st_pm, basis_list_int_vecs, supp_dict = spm_signal(
        h_func, t_list_convolve, kwargs, basis_list, supp_keys=supp_keys, opts=opts
    )

    # Short-time-Fourier-transform
    atw_p = (
        np.array(
            [
                atw_convolve_single_ω(
                    st_pm[0], t_list_convolve, ω, kwargs, extend=False
                )
                for ω in ω_list_p
            ]
        )
        .swapaxes(0, 1)
        .swapaxes(1, 2)[:-1]
    )
    atw_m = (
        np.array(
            [
                atw_convolve_single_ω(
                    st_pm[1], t_list_convolve, ω, kwargs, extend=False
                )
                for ω in ω_list_m
            ]
        )
        .swapaxes(0, 1)
        .swapaxes(1, 2)[:-1]
    )
    atw_pm = np.array([atw_p, atw_m])

    # print("atw_pm: ", atw_pm.shape)
    # print("basis_list_int_vecs: ", basis_list_int_vecs.shape)
    atw_pm = atw_pm[:, :, len(fringe) : -len(fringe)]
    basis_list_int_vecs = basis_list_int_vecs[len(fringe) : -len(fringe)]

    ############################################################################
    # WRAPPER
    ############################################################################

    k_jj, supp_dict_filter = kjj_filter_func(
        atw_pm, t_list, ω_list, kwargs, go_back=False, supp_keys=supp_keys
    )
    supp_dict |= supp_dict_filter

    k_jj_sch = np.einsum(
        "tij,tik,tjl->tkl", k_jj, basis_list_int_vecs.conj(), basis_list_int_vecs
    )

    for key in supp_keys:
        try:
            supp_dict[key] = locals()[key]
        except KeyError:
            pass

    return k_jj_sch, supp_dict


def kjj_stft_wrapper(
    h_func, t_list, kwargs, basis_list=None, supp_keys=None, opts=None, ω_list=None
):
    """
    Wrapper for calculating the kinetic coefficient matrix list for the STFT
    NAME. Consists of
    1. propagating the closed system dynamics
    2. extracting the expansion coefficients
    3. Performing the STFT
    4. Calling `kjj_filter_func` to get the coarse grained list of coefficient
    matrices
    :param h_func: Hamiltonian function, returns qt.Qobj
    :param t_list: list of time points
    :param kwargs: keyword arguments
    :param basis_list: list of basis operators. Expected to be a np.ndarray
    :param supp_keys: names of objects to be returned in `supp_dict`
    :param opts: QuTiP solver options dictionary
    :param ω_list: List of frequencies. If None, sample 1000 points with range
    given by STFT window size `kwargs["τw"]`
    :return: list of kinetic coefficient matrices, supplemental dict
    """
    raise DeprecationWarning
    if supp_keys is None:
        supp_keys = []

    basis_mat = basis_list.reshape(4, 4).T
    basis_mat_inv = np.linalg.inv(basis_mat)
    sp_np, sm_np = qt.sigmap(), qt.sigmam()

    t_list_convolve, fringe, dt = extend_t_list_for_convolution(t_list, kwargs)

    if ω_list is None:
        ω_list, dω = np.linspace(
            -20 * 2 * np.pi / kwargs["τw"],
            20 * 2 * np.pi / kwargs["τw"],
            1000,
            retstep=True,
        )
    else:
        dω = ω_list[1] - ω_list[0]

    ω_list_pm = shift_ω_list_pm(ω_list, kwargs)
    ω_list_p, ω_list_m = ω_list_pm

    t0 = time.time()
    # Propagator list
    prop_list_convolve = qtools.qt_to_np(
        qt.propagator(h_func, t_list_convolve, args=kwargs, options=opts)
    )
    logger.debug("Computed %d propagators in %.4f s", len(prop_list_convolve), time.time() - t0)
    prop_list = prop_list_convolve[fringe.size : -fringe.size]

    # "Anti-propagate" basis operators and expand in time-independent basis
    basis_list_int = np.einsum(
        "tij,njk,tkl->tnil", prop_list, basis_list, prop_list.conj().swapaxes(-1, -2)
    ).reshape(
        t_list.size, len(basis_list), 4
    )  # shape=(t_list, basis, matrix)
    basis_list_int_vecs = np.einsum("ij,tnj->tni", basis_mat_inv, basis_list_int)[
        :, :-1, :-1
    ]
    # shape=(t_list, old basis, new basis)

    sp_list = np.einsum(
        "tij,jk,tkl->til",
        prop_list_convolve.conj().swapaxes(-1, -2),
        sp_np,
        prop_list_convolve,
    )
    sm_list = np.einsum(
        "tij,jk,tkl->til",
        prop_list_convolve.conj().swapaxes(-1, -2),
        sm_np,
        prop_list_convolve,
    )
    # shape: (t, j, l)

    sp_qpm_vecs = (basis_mat_inv @ sp_list.reshape(t_list_convolve.size, 4).T) * np.exp(
        1j * kwargs["ωL"] * t_list_convolve
    )
    sm_qpm_vecs = (basis_mat_inv @ sm_list.reshape(t_list_convolve.size, 4).T) * np.exp(
        -1j * kwargs["ωL"] * t_list_convolve
    )

    # Short-time-Fourier-transform
    atw_p = (
        np.array(
            [atw_convolve_single_ω(sp_qpm_vecs, t_list, ω, kwargs) for ω in ω_list_p]
        )
        .swapaxes(0, 1)
        .swapaxes(1, 2)[:-1]
    )
    atw_m = (
        np.array(
            [atw_convolve_single_ω(sm_qpm_vecs, t_list, ω, kwargs) for ω in ω_list_m]
        )
        .swapaxes(0, 1)
        .swapaxes(1, 2)[:-1]
    )

    atw_pm = np.array([atw_p, atw_m])

    ############################################################################
    # WRAPPER
    ############################################################################

    k_jj, supp_dict = kjj_filter_func(
        atw_pm, t_list, ω_list, kwargs, go_back=False, supp_keys=supp_keys
    )

    k_jj_sch = np.einsum(
        "tij,tik,tjl->tkl", k_jj, basis_list_int_vecs.conj(), basis_list_int_vecs
    )

    for key in supp_keys:
        try:
            supp_dict[key] = locals()[key]
        except KeyError:
            pass

    return k_jj_sch, supp_dict


def plot_atw(atw, t_list, ω_list, kwargs, label=None, plot_keys=None, ω_cut_off=1):
    """
    Plot the STFT-ed signal `atw` over a times `t_list` and frequencies `ω_list`
    The axis of `atw` should be (j,t,w) where `j` enumerates basis operator,
    `t` enumerates time and `w` enumerates frequency.
    :param atw: the signal
    :param t_list: times
    :param ω_list: frequency
    :return:
    """
    if plot_keys is None:
        plot_keys = ["spectrum"]

    dt = t_list[1] - t_list[0]
    ξtw, ϕtw, dϕtw, diabatic_times = process_atw(atw, dt)

    ωξ_max = ω_list[np.argmax(ξtw, axis=2)]
    ξ_max = np.max(ξtw, axis=2)

    ω_range = ω_list.max() - ω_list.min()

    fig, ax = plt.subplots(len(plot_keys), atw.shape[0], figsize=(14, 4*len(plot_keys)))

    if len(plot_keys) == 1:
        ax = [ax]
    for j, pkey in enumerate(plot_keys):
        for i, (amp, phase, dphase, dτ) in enumerate(
            zip(ξtw, ϕtw, dϕtw, diabatic_times)
        ):
            if pkey == "spectrum":
                ax[j][i].imshow(
                    amp.T,
                    extent=[min(t_list), max(t_list), min(ω_list), max(ω_list)],
                    aspect="auto",
                    origin="lower",
                )

                ax[j][i].plot(t_list, ωξ_max[i], color="red")

                ax[j][i].set_title(f"s+ expansion in xpm[{i + 1}]")
                ax[j][i].set_xlabel("time")
                ax[j][i].set_ylabel("frequency")

                ax[j][i].set_ylim(
                    np.mean(ω_list) - ω_range / 2 * ω_cut_off,
                    np.mean(ω_list) + ω_range / 2 * ω_cut_off,
                )

                ax2 = ax[j][i].twinx()
                ax2.plot(t_list, kwargs["dΩ_func"](t_list, kwargs), color="lime")

            if pkey == "central_peak":
                ax[j][i].plot(t_list, ξ_max[i])
                ax[j][i].set_title("Central peak hight")
                ax[j][i].set_xlabel("time")
                ax[j][i].set_ylabel("Amplitude")

                ax2 = ax[j][i].twinx()
                ax2.plot(t_list, kwargs["dΩ_func"](t_list, kwargs), color="lime")

            if pkey == "central_peak_pos":
                ax[j][i].plot(t_list, ωξ_max[i])
                ax[j][i].set_title("Central peak position")
                ax[j][i].set_xlabel("time")
                ax[j][i].set_ylabel("frequency")

                ax2 = ax[j][i].twinx()
                ax2.plot(t_list, kwargs["dΩ_func"](t_list, kwargs),
                         color="lime")

            if pkey == "bcf_peak":
                ax[j][i].plot(t_list, kwargs["bcf_func"](ωξ_max[i], kwargs))
                try:
                    ax[j][i].axvspan(
                        -kwargs["A"] / 2 - kwargs["τw"] / 2,
                        -kwargs["A"] / 2 + kwargs["τw"] / 2,
                        color="grey",
                        alpha=0.5,
                    )
                    ax[j][i].axvspan(
                        kwargs["A"] / 2 - kwargs["τw"] / 2,
                        kwargs["A"] / 2 + kwargs["τw"] / 2,
                        color="grey",
                        alpha=0.5,
                    )
                except KeyError:
                    pass
                ax[j][i].twinx().plot(
                    t_list,
                    kwargs["dΩ_func"](t_list, kwargs),
                    color="red",
                    linestyle="--",
                )
                ax[j][i].set_title("BCF sampled at peak")

    if label is not None:
        fig.suptitle(label, fontsize=20)
    plt.tight_layout()
    plt.show()


def plot_me_results(me_result, t_list, kwargs, e_ops_names, e_ops_select):
    """
    Plot the expectation values as a function of time after master equation
    propagation. Plots ground/excited state population + expectation values
    given by names in `e_ops_select`. Total list of operators are given in
    `e_ops_names`.
    NOTE: This is heavily specialized for TLS propagation!
    :param me_result: qt.results object containing the expectation values
    :param t_list: list of time points
    :param kwargs: keyword arguments
    :param e_ops_names: List of all expectation value operators
    :param e_ops_select: List of expectation values operators to be plotted
    :return:
    """
    fig, ax = plt.subplots(
        1, len(e_ops_select) + 1, figsize=(3 * len(e_ops_select) + 3, 3)
    )

    c0 = ax[0].plot(t_list, me_result.expect[0], label="gs")[0].get_color()
    c1 = ax[0].plot(t_list, me_result.expect[1], label="es")[0].get_color()
    ax[0].set_ylim(-0.1, 1.1)
    ax[0].axhline(0, color="black")
    ax[0].axhline(1, color="black")
    ax[0].set_title("Population")
    ax[0].legend()

    for ie, e_name in enumerate(e_ops_select):
        try:
            ax[ie + 1].plot(t_list, me_result.expect[e_ops_names.index(e_name)])
            ax[ie + 1].set_title(e_name)
        except ValueError:
            pass

    for cax in ax:
        cax.set_xlabel("time")
        ax2 = cax.twinx()
        ax2.plot(t_list, kwargs["dΩ_func"](t_list, kwargs), color="red", linestyle="--")
    plt.tight_layout()
    plt.show()


def plot_positivity(k_evals, t_list, kwargs):
    """
    Plot the positivity / negativity and their ratio for given list `k_evals`
    of eigenvalues.
    :param k_evals: List of eigenvalues
    :param t_list: list of time points
    :param kwargs: keyword arguments
    :return:
    """
    c_neg, c_pos = k_evals.min(axis=-1), k_evals.max(axis=1)

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].plot(t_list, c_neg, label="negativity")
    ax[0].plot(t_list, c_pos, label="positivity")
    ax[0].legend()
    ax[1].plot(t_list, np.abs(c_neg) / np.abs(c_pos), label="neg/pos")
    ax[1].legend()

    for cax in ax:
        cax.set_xlabel("time")
        ax2 = cax.twinx()
        ax2.plot(t_list, kwargs["dΩ_func"](t_list, kwargs), color="red", linestyle="--")
    fig.suptitle("Positivity")
    plt.tight_layout()
    plt.show()

class me_generator:
    sx, sy, sz = qt.sigmax(), qt.sigmay(), qt.sigmaz()
    def __init__(self, kwargs, *args, **add_kwargs):
        self.kwargs = kwargs.copy()
        if "dΔ_func" not in self.kwargs:
            self.kwargs["dΔ_kwargs"] = {"value": kwargs["ω0"] - kwargs["ωL"]}
            self.kwargs["dΔ_func"] = stools.ConstFunc(key="dΔ_kwargs")
            self.kwargs["ddΔ_func"] = stools.DConstFunc(key="dΔ_kwargs")

    def h_super(self, t, interpolate=False):
        # del self.kwargs["dΔ_func"].integral
        # del self.kwargs["dΔ_func"].derivative
        # del self.kwargs["dΩ_func"].integral
        # el self.kwargs["dΩ_func"].derivative
        if interpolate:
            sx_factor = self.kwargs["dΩ_func"](t, self.kwargs)
            sz_factor = self.kwargs["dΔ_func"](t, self.kwargs)
            args = {}
        else:
            sx_factor = self.kwargs["dΩ_func"]
            sz_factor = self.kwargs["dΔ_func"]
            args = self.kwargs

        h_evo = qt.QobjEvo(
            [
                [
                    qt.sigmax() * self.kwargs["d"] * self.kwargs["E0"] / 2,
                    sx_factor,
                ],
                [qt.sigmaz() / 2, sz_factor],
            ],
            tlist=t,
            args=args,
        )
        h_super_evo = -1j * (qt.spre(h_evo) - qt.spost(h_evo))
        return h_super_evo, h_evo

    @staticmethod
    def h(t, kwargs=None, **parameters):
        """Return the driven system Hamiltonian in the rotating frame."""
        kwargs = parameters if kwargs is None else kwargs
        return me_generator.sx / 2 * kwargs["E0"] * kwargs["d"] * kwargs["dΩ_func"](t, kwargs) + \
               me_generator.sz / 2 * kwargs["dΔ_func"](t, kwargs)

    @staticmethod
    def _hx_lab(t, kwargs):
        return 1 / 2 * np.cos(kwargs["ωL"] * t) * kwargs["E0"] * kwargs["d"] * \
               kwargs["dΩ_func"](t, kwargs)

    @staticmethod
    def _hy_lab(t, kwargs):
        return 1 / 2 * np.sin(kwargs["ωL"] * t) * kwargs["E0"] * kwargs["d"] * \
               kwargs["dΩ_func"](t, kwargs)

    @staticmethod
    def h_lab(t, kwargs=None, **parameters):
        """Return the driven system Hamiltonian in the lab frame."""
        kwargs = parameters if kwargs is None else kwargs
        out = 0
        out += me_generator._hx_lab(t, kwargs) * me_generator.sx
        out += me_generator._hy_lab(t, kwargs) * me_generator.sy
        out += kwargs["ω0"] * me_generator.sz / 2
        return out

    @staticmethod
    def op_basis_to_supers(basis_list):
        return [
            [qtools.lindblad_dissipator(qt.Qobj(a), qt.Qobj(b)) for b in
             basis_list]
            for a in basis_list
        ]

class cgme_generator(me_generator):
    def __init__(self, *args, **add_kwargs):
        try:
            kwargs = add_kwargs["kwargs"]
            t_list = add_kwargs["t_list"]
            basis_list = add_kwargs["basis_list"]
            super(cgme_generator, self).__init__(kwargs)

            self.dt = t_list[1] - t_list[0]
            self.t_list = t_list

            self.basis_list = basis_list

            self.basis_mat = basis_list.reshape(4, 4).T
            self.basis_mat_inv = np.linalg.inv(self.basis_mat)
            self.sp_np, self.sm_np = qt.sigmap(), qt.sigmam()

            if "opts" in add_kwargs:
                self.opts = add_kwargs["opts"]
            else:
                self.opts = {"max_step": self.dt / 100}

            self.supp_dict = {}
            self.supers = self.op_basis_to_supers(self.basis_list)

            self.propagated = False
        except KeyError:
            if "file_path" in add_kwargs:
                self.load(add_kwargs["file_path"])
            else:
                raise ValueError

    def propagate_closed(self, tA_list, progress_bar=False, supp_keys=None, rotating_frame=True):
        self.tA_list = tA_list
        self.dtA = self.tA_list[1] - self.tA_list[0]
        prop_list = np.zeros(shape=(self.t_list.size, 2 * self.tA_list.size - 1, 2, 2), dtype=complex)
        progress_logger = logger
        handler = None
        if isinstance(progress_bar, str):
            handler = logging.FileHandler(progress_bar, mode="w")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            progress_logger = logging.Logger(f"{__name__}.propagation", level=logging.INFO)
            progress_logger.addHandler(handler)

        interval = max(1, (self.t_list.size + 9) // 10)
        try:
            for i, t in enumerate(self.t_list):
                prop_forw = qt.propagator(self.h, t + self.tA_list, args=self.kwargs)
                prop_back = qt.propagator(self.h, t - self.tA_list, args=self.kwargs)
                prop_list[i] = qtools.qt_to_np(prop_back[1:][::-1] + prop_forw)
                completed = i + 1
                if progress_bar and (completed % interval == 0 or completed == self.t_list.size):
                    progress_logger.info("Propagated %d of %d time points", completed, self.t_list.size)
        finally:
            if handler is not None:
                handler.close()

        self.tA_list = np.array(list(-self.tA_list[1:][::-1]) + list(self.tA_list))
        self.prop_list = prop_list

        if rotating_frame:
            tt_mesh, cc_mesh = np.meshgrid(self.t_list, self.tA_list, indexing="ij")
            rot_frame_exp = np.exp(-1j * self.kwargs["ωL"] / 2 * (tt_mesh + cc_mesh))
            rot_frame_prop = np.zeros_like(self.prop_list)
            rot_frame_prop[:, :, 0, 0] = rot_frame_exp
            rot_frame_prop[:, :, 1, 1] = rot_frame_exp.conj()
            prop_list_rot = self.prop_list.copy()
            self.prop_list = np.einsum("tcij,tcjk->tcik", rot_frame_prop, self.prop_list)

        self.prop_list_dag = self.prop_list.copy().conj().swapaxes(-1, -2)
        self.propagated = True

        if supp_keys is None:
            supp_keys = []
        for key in supp_keys:
            try:
                self.supp_dict[key] = locals()[key]
            except KeyError:
                pass

    def dump(self, file_name):
        if not self.propagated:
            raise ValueError
        with open(file_name, "wb") as file:
            pickle.dump(self.__dict__, file)

    def load(self, file_name):
        with open(file_name, "rb") as file:
            c_dict = pickle.load(file)
            for key, item in c_dict.items():
                self.__setattr__(key, item)

    def cgme_a_jj(self, op, ϵ_list=None, supp_keys=None):
        if ϵ_list is None:
            ϵ_max = 50 * np.pi / self.kwargs["τc"]
            ϵ_list, dϵ = np.linspace(-ϵ_max, ϵ_max, 500, retstep=True)

        self.ϵ_list = ϵ_list
        self.op = op
        dϵ = ϵ_list[1] - ϵ_list[0]

        a_ttA = np.einsum("tcij,jk,tckl->tcil", self.prop_list_dag, op, self.prop_list)
        ϵtA_mesh = np.einsum("i,j->ij", ϵ_list, self.tA_list)
        a_tϵ_int = np.einsum("ea,taij->teij", np.exp(1j * ϵtA_mesh), a_ttA) * self.dtA
        prefac_ϵ = np.sqrt(self.kwargs["bcf_func"](ϵ_list, kwargs=self.kwargs) / (2 * np.pi * (self.tA_list.max() - self.tA_list.min())))

        a_tϵ = np.einsum("e,teij->teij", prefac_ϵ, a_tϵ_int)
        a_tϵ_vecs = np.einsum("ij,tej->tei", self.basis_mat_inv, a_tϵ.reshape(self.t_list.size, ϵ_list.size, 4))
        a_jj = np.einsum("tei,tej->tij", a_tϵ_vecs, a_tϵ_vecs.conj()) * dϵ

        if supp_keys is None:
            supp_keys = []
        for key in supp_keys:
            try:
                self.supp_dict[key] = locals()[key]
            except KeyError:
                pass

        return a_jj

    def liouvillian(self, a_jj):
        xpm_supers_evo = [[qt.QobjEvo([[self.supers[i][j], a_jj[:, i, j]]], tlist=self.t_list)
                           for i in range(4)]
                          for j in range(4)]

        l_super_cgme = sum(sum(x) for x in xpm_supers_evo)
        return l_super_cgme

    def liouvillian_wrapper(self, op, ϵ_list=None, supp_keys=None):
        a_jj = self.cgme_a_jj(op, ϵ_list, supp_keys)
        return self.liouvillian(a_jj)

class stft_generator(me_generator):
    """
    Generator for STFT master equation for a driven TLS. The idea of this class
    is that we may want to study different parameters that require solving the
    same closed system Schroedinger equation. In order to be compatible e.g.
    with different choice of τw, we specify the time step `dt` such that t_list
    is commensurate with t=0.

    Therefore the class also tracks the parameters of the system. They should
    not be changed after initializiation. The exception are parameters belonging
    to the NAME, i.e. 'τw', 'τc', any bcf parameters
    """
    def __init__(self, t_list, kwargs, basis_list, extend=True, opts=None, *args, **add_kwargs):
        super(stft_generator, self).__init__(kwargs)
        self.dt = t_list[1] - t_list[0]
        self.t_list = t_list

        self.t_list_convolve = None
        self.fringe = None
        if extend:
            t_list_convolve, _, _ = extend_t_list_for_convolution(self.t_list,
                                                                        self.kwargs)
            self.t_list_convolve = t_list_convolve

        self.basis_list = basis_list

        self.basis_mat = basis_list.reshape(4, 4).T
        self.basis_mat_inv = np.linalg.inv(self.basis_mat)
        self.sp_np, self.sm_np = qt.sigmap(), qt.sigmam()

        self.opts = opts
        if self.opts is None:
            self.opts = {"max_step": self.dt / 100}

        self.supp_dict = {}
        self.store_results_τw = {}
        self.supers = self.op_basis_to_supers(self.basis_list)

        self.propagated = False

    def propagate_closed(self, supp_keys=None):
        if supp_keys is None:
            supp_keys = []

        self.prop_list = qtools.qt_to_np(
            qt.propagator(self.h, self.t_list_convolve, options=self.opts, args=self.kwargs))

        # propagate interaction operators
        self.sp_list = np.einsum(
            "tij,jk,tkl->til",
            self.prop_list.conj().swapaxes(-1, -2),
            self.sp_np,
            self.prop_list,
        )
        self.sm_list = np.einsum(
            "tij,jk,tkl->til",
            self.prop_list.conj().swapaxes(-1, -2),
            self.sm_np,
            self.prop_list,
        )
        # shape: (t, j, l)

        # Expand propagated operators in given operator basis
        self.sp_qpm_vecs = (self.basis_mat_inv @ self.sp_list.reshape(self.t_list_convolve.size,
                                                       4).T) * np.exp(
            1j * self.kwargs["ωL"] * self.t_list_convolve
        )
        self.sm_qpm_vecs = (self.basis_mat_inv @ self.sm_list.reshape(self.t_list_convolve.size,
                                                       4).T) * np.exp(
            -1j * self.kwargs["ωL"] * self.t_list_convolve
        )

        self.st_pm = np.array([self.sp_qpm_vecs, self.sm_qpm_vecs])

        ############################################################################
        # "Anti-propagate" basis operators and expand in time-independent basis
        ############################################################################

        self.basis_list_int = np.einsum(
            "tij,njk,tkl->tnil", self.prop_list, self.basis_list,
            self.prop_list.conj().swapaxes(-1, -2)
        ).reshape(
            self.t_list_convolve.size, len(self.basis_list), 4
        )  # shape=(t_list, basis, matrix)
        self.basis_list_int_vecs = np.einsum("ij,tnj->tni", self.basis_mat_inv,
                                        self.basis_list_int)[
                              :, :-1, :-1
                              ]
        # shape=(t_list, old basis, new basis)

        for key in supp_keys:
            try:
                self.supp_dict[key] = locals()[key]
            except KeyError:
                pass

        self.propagated = True

    def short_time_fourier_transform(self, kwargs, ω_list=None, store_results=False, supp_keys=None):
        if not self.propagated:
            raise ValueError

        if ω_list is None:
            ω_list, dω = np.linspace(
                -20 * 2 * np.pi / kwargs["τw"],
                20 * 2 * np.pi / kwargs["τw"],
                1000,
                retstep=True,
            )
        else:
            dω = ω_list[1] - ω_list[0]

        # Shift frequency list
        ω_list_pm = shift_ω_list_pm(ω_list, kwargs)
        ω_list_p, ω_list_m = ω_list_pm

        # Short-time-Fourier-transform
        atw_p = (
            np.array(
                [
                    atw_convolve_single_ω(
                        self.st_pm[0], self.t_list_convolve, ω, kwargs, extend=False
                    )
                    for ω in ω_list_p
                ]
            )
                .swapaxes(0, 1)
                .swapaxes(1, 2)[:-1]
        )
        atw_m = (
            np.array(
                [
                    atw_convolve_single_ω(
                        self.st_pm[1], self.t_list_convolve, ω, kwargs, extend=False
                    )
                    for ω in ω_list_m
                ]
            )
                .swapaxes(0, 1)
                .swapaxes(1, 2)[:-1]
        )
        atw_pm = np.array([atw_p, atw_m])

        # print("atw_pm: ", atw_pm.shape)
        # print("basis_list_int_vecs: ", basis_list_int_vecs.shape)

        fringe = np.arange(0, kwargs["τw"], self.dt)[1:]
        atw_pm = atw_pm[:, :, len(fringe): -len(fringe)]
        t_list = self.t_list_convolve[len(fringe): -len(fringe)]
        basis_list_int_vecs = self.basis_list_int_vecs[len(fringe): -len(fringe)]

        if store_results:
            self.store_results_τw[kwargs["τw"]] = {
                "atw_pm": atw_pm,
                "basis_list_int_vecs": basis_list_int_vecs,
                "t_list": self.t_list.copy(),
                "ω_list": ω_list
            }
        if supp_keys is None:
            supp_keys = []
        for key in supp_keys:
            try:
                self.supp_dict[key] = locals()[key]
            except KeyError:
                pass

        return atw_pm, basis_list_int_vecs, t_list, ω_list


    def k_jj(self, atw_pm, basis_list_int_vecs, t_list, ω_list, kwargs, supp_keys=None, mode="sch"):
        if supp_keys is None:
            supp_keys = []
        k_jj, supp_dict = kjj_filter_func(
            atw_pm, t_list, ω_list, kwargs, go_back=False, supp_keys=supp_keys
        )
        if mode == "sch":
            k_jj = np.einsum(
                "tij,tik,tjl->tkl", k_jj, basis_list_int_vecs.conj(),
                basis_list_int_vecs
            )
        elif mode == "int":
            k_jj = k_jj
        else:
            raise ValueError

        for key in supp_keys:
            try:
                self.supp_dict[key] = locals()[key]
            except KeyError:
                pass

        return k_jj, supp_dict

    def liouvillian_wrapper(self, kwargs, ω_list=None, supp_keys=None):
        # Note that the `kwargs` are only used to perform the coarse graining and the STFT
        atw_pm, basis_list_int_vecs, t_list, ω_list = self.short_time_fourier_transform(kwargs, ω_list=ω_list, store_results=False, supp_keys=supp_keys)
        k_jj, _ = self.k_jj(atw_pm, basis_list_int_vecs, t_list, ω_list, kwargs, mode="sch", supp_keys=supp_keys)
        return self.liouvillian(t_list, k_jj)

    def liouvillian(self, t_list, k_jj):
        xpm_supers_evo = [
            [qt.QobjEvo([[self.supers[i][j], k_jj[:, j, i]]], tlist=t_list)
             for i in range(3)]
            for j in range(3)]

        liouvillian = sum(sum(x) for x in xpm_supers_evo)
        liouvillian.k_jj = k_jj
        return liouvillian


class aqme_generator(me_generator):
    def __init__(self, kwargs, *args, **add_kwargs):
        """
        init for `aqme_generator`
        :param kwargs:
        :type kwargs:
        :return:
        :rtype:
        """
        super(aqme_generator, self).__init__(kwargs)

    def angles(self, t):
        Ω = self.kwargs["dΩ_func"](t, self.kwargs)
        Δ = self.kwargs["dΔ_func"](t, self.kwargs)

        θ = np.arctan(Ω / Δ)
        ϕ = np.pi * (1 - np.sign(Ω)) / 2
        out = np.array([θ, ϕ])
        return out

    def ν(self, t):
        Ω = self.kwargs["dΩ_func"](t, self.kwargs)
        Δ = self.kwargs["dΔ_func"](t, self.kwargs)

        ν = np.sqrt(Ω ** 2 + Δ ** 2)
        return ν

    def evals(self, t):
        ν = self.ν(t)
        return np.array([ν / 2, -ν / 2])

    def dyn_angles(self, t):
        evals = self.evals(t)
        out = -scintegrate.cumulative_trapezoid(evals, x=t, initial=0, axis=-1)
        return out

    def dyn_phases(self, t):
        angles = self.dyn_angles(t)
        return np.exp(1j * angles)

    def vec1(self, t):
        θ, ϕ = self.angles(t)
        return np.array([np.cos(θ / 2), np.sin(θ / 2)])

    def vec2(self, t):
        θ, ϕ = self.angles(t)
        return np.array([-np.sin(θ / 2), np.cos(θ / 2)])

    def eigenoperator_basis(self, t):
        vec1, vec2 = self.vec1(t), self.vec2(t)
        return np.array(
            [np.einsum("i,j->ij", x, y) for x in [vec1, vec2] for y in [vec1, vec2]]
        )

    def k_jj_int(self, t, basis_list=None, mode="herm"):
        ωL = self.kwargs["ωL"]

        def Γ(ω):
            return self.kwargs["bcf_func"](-ω, self.kwargs)

        def f_func(ω):
            return ff_avg(ω, self.kwargs)

        def Ω(t):
            return self.kwargs["Ω_func"](t, self.kwargs)

        def dΩ(t):
            return self.kwargs["dΩ_func"](t, self.kwargs)

        ν = self.ν(t)
        Δ = self.kwargs["dΔ_func"](t, self.kwargs)

        θ, ϕ = self.angles(t)

        def arr11(t):
            aux0 = (
                (f_func(0.0))
                + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * (f_func((2.0 * ωL))))
            ) * (Γ((-ωL)))
            aux1 = (
                (f_func(0.0))
                + ((np.exp(((0.0 + -2.0j) * (t * ωL)))) * (f_func((-2.0 * ωL))))
            ) * (Γ(ωL))
            output = 0.25 * ((((np.sin(θ)) ** 2)) * (aux0 + aux1))
            return output

        def arr12(t):
            aux0 = (-1.0 + (np.cos(θ))) * (
                (f_func(((2.0 * ωL) - (ν * (np.sign(Δ))))))
                * (Γ(((ν * (np.sign(Δ))) - ωL)))
            )
            aux1 = (1.0 + (np.cos(θ))) * (
                (f_func(((-2.0 * ωL) - (ν * (np.sign(Δ))))))
                * (Γ((ωL + (ν * (np.sign(Δ))))))
            )
            aux2 = ((-1.0 + (np.cos(θ))) * (Γ(((ν * (np.sign(Δ))) - ωL)))) + (
                (1.0 + (np.cos(θ))) * (Γ((ωL + (ν * (np.sign(Δ))))))
            )
            aux3 = aux1 + (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((f_func(((-ν * (np.sign(Δ)))))) * aux2)
            )
            aux4 = (
                np.exp(((0.0 + -1.0j) * ((2.0 * (t * ωL)) + ((np.sign(Δ)) * (Ω(t))))))
            ) * ((np.sin(θ)) * (((np.exp(((0.0 + 4.0j) * (t * ωL)))) * aux0) + aux3))
            output = 0.25 * aux4
            return output

        def arr13(t):
            aux0 = (1.0 + (np.cos(θ))) * (
                (f_func(((2.0 * ωL) + (ν * (np.sign(Δ))))))
                * (Γ((((-ν * (np.sign(Δ)))) - ωL)))
            )
            aux1 = (-1.0 + (np.cos(θ))) * (
                (f_func(((-2.0 * ωL) + (ν * (np.sign(Δ))))))
                * (Γ((ωL - (ν * (np.sign(Δ))))))
            )
            aux2 = ((1.0 + (np.cos(θ))) * (Γ((((-ν * (np.sign(Δ)))) - ωL)))) + (
                (-1.0 + (np.cos(θ))) * (Γ((ωL - (ν * (np.sign(Δ))))))
            )
            aux3 = ((np.exp(((0.0 + 4.0j) * (t * ωL)))) * aux0) + (
                aux1
                + (
                    (np.exp(((0.0 + 2.0j) * (t * ωL))))
                    * ((f_func((ν * (np.sign(Δ))))) * aux2)
                )
            )
            aux4 = (
                np.exp(
                    (
                        ((0.0 + -2.0j) * (t * ωL))
                        + ((0.0 + 1.0j) * ((np.sign(Δ)) * (Ω(t))))
                    )
                )
            ) * ((np.sin(θ)) * aux3)
            output = 0.25 * aux4
            return output

        def arr14(t):
            aux0 = (
                ((-(np.exp(((0.0 + -2.0j) * (t * ωL)))) * (f_func((-2.0 * ωL)))))
                - (f_func(0.0))
            ) * (Γ(ωL))
            aux1 = (
                (f_func(0.0))
                + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * (f_func((2.0 * ωL))))
            ) * (Γ((-ωL)))
            output = 0.25 * ((((np.sin(θ)) ** 2)) * (aux0 - aux1))
            return output

        def arr21(t):
            aux0 = (np.exp(((0.0 + 4.0j) * (t * ωL)))) * (
                (1.0 + (np.cos(θ)))
                * ((f_func(((2.0 * ωL) + (ν * (np.sign(Δ)))))) * (Γ((-ωL))))
            )
            aux1 = (f_func((ν * (np.sign(Δ))))) * (
                ((-1.0 + (np.cos(θ))) * (Γ((-ωL)))) + ((1.0 + (np.cos(θ))) * (Γ(ωL)))
            )
            aux2 = (
                (-1.0 + (np.cos(θ)))
                * ((f_func(((-2.0 * ωL) + (ν * (np.sign(Δ)))))) * (Γ(ωL)))
            ) + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * aux1)
            aux3 = (
                np.exp(
                    (
                        ((0.0 + -2.0j) * (t * ωL))
                        + ((0.0 + 1.0j) * ((np.sign(Δ)) * (Ω(t))))
                    )
                )
            ) * ((np.sin(θ)) * (aux0 + aux2))
            output = 0.25 * aux3
            return output

        def arr22(t):
            aux0 = ((-1.0 + (np.cos(θ))) * (f_func(0.0))) + (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((1.0 + (np.cos(θ))) * (f_func((2.0 * ωL))))
            )
            aux1 = ((1.0 + (np.cos(θ))) * (f_func(0.0))) + (
                (np.exp(((0.0 + -2.0j) * (t * ωL))))
                * ((-1.0 + (np.cos(θ))) * (f_func((-2.0 * ωL))))
            )
            aux2 = ((-1.0 + (np.cos(θ))) * (aux0 * (Γ(((ν * (np.sign(Δ))) - ωL))))) + (
                2.0
                * (
                    (((np.cos((0.5 * θ))) ** 2))
                    * (aux1 * (Γ((ωL + (ν * (np.sign(Δ)))))))
                )
            )
            output = 0.25 * aux2
            return output

        def arr23(t):
            aux0 = ((np.cos((0.5 * θ))) ** 4.0) * (
                (f_func((2.0 * (ωL + (ν * (np.sign(Δ)))))))
                * (Γ((((-ν * (np.sign(Δ)))) - ωL)))
            )
            aux1 = (f_func(((-2.0 * ωL) + (2.0 * (ν * (np.sign(Δ))))))) * (
                ((np.sin((0.5 * θ))) ** 4.0) * (Γ((ωL - (ν * (np.sign(Δ))))))
            )
            aux2 = (((np.sin(θ)) ** 2)) * (
                (Γ((((-ν * (np.sign(Δ)))) - ωL))) + (Γ((ωL - (ν * (np.sign(Δ))))))
            )
            aux3 = (
                (4.0 * ((np.exp(((0.0 + 4.0j) * (t * ωL)))) * aux0)) + (4.0 * aux1)
            ) - (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((f_func((2.0 * (ν * (np.sign(Δ)))))) * aux2)
            )
            output = 0.25 * (
                (np.exp(((0.0 + -2.0j) * ((t * ωL) - ((np.sign(Δ)) * (Ω(t))))))) * aux3
            )
            return output

        def arr24(t):
            aux0 = (np.exp(((0.0 + 4.0j) * (t * ωL)))) * (
                (1.0 + (np.cos(θ)))
                * ((f_func(((2.0 * ωL) + (ν * (np.sign(Δ)))))) * (Γ((-ωL))))
            )
            aux1 = (f_func((ν * (np.sign(Δ))))) * (
                ((-1.0 + (np.cos(θ))) * (Γ((-ωL)))) + ((1.0 + (np.cos(θ))) * (Γ(ωL)))
            )
            aux2 = (
                (-1.0 + (np.cos(θ)))
                * ((f_func(((-2.0 * ωL) + (ν * (np.sign(Δ)))))) * (Γ(ωL)))
            ) + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * aux1)
            aux3 = (
                np.exp(
                    (
                        ((0.0 + -2.0j) * (t * ωL))
                        + ((0.0 + 1.0j) * ((np.sign(Δ)) * (Ω(t))))
                    )
                )
            ) * ((np.sin(θ)) * (aux0 + aux2))
            output = -0.25 * aux3
            return output

        def arr31(t):
            aux0 = (np.exp(((0.0 + 4.0j) * (t * ωL)))) * (
                (-1.0 + (np.cos(θ)))
                * ((f_func(((2.0 * ωL) - (ν * (np.sign(Δ)))))) * (Γ((-ωL))))
            )
            aux1 = (f_func(((-ν * (np.sign(Δ)))))) * (
                ((1.0 + (np.cos(θ))) * (Γ((-ωL)))) + ((-1.0 + (np.cos(θ))) * (Γ(ωL)))
            )
            aux2 = (
                (1.0 + (np.cos(θ)))
                * ((f_func(((-2.0 * ωL) - (ν * (np.sign(Δ)))))) * (Γ(ωL)))
            ) + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * aux1)
            aux3 = (
                np.exp(((0.0 + -1.0j) * ((2.0 * (t * ωL)) + ((np.sign(Δ)) * (Ω(t))))))
            ) * ((np.sin(θ)) * (aux0 + aux2))
            output = 0.25 * aux3
            return output

        def arr32(t):
            aux0 = (((-1.0 + (np.cos(θ))) ** 2)) * (
                (f_func(((2.0 * ωL) + (-2.0 * (ν * (np.sign(Δ)))))))
                * (Γ(((ν * (np.sign(Δ))) - ωL)))
            )
            aux1 = ((np.cos((0.5 * θ))) ** 4.0) * (
                (f_func((-2.0 * (ωL + (ν * (np.sign(Δ)))))))
                * (Γ((ωL + (ν * (np.sign(Δ))))))
            )
            aux2 = (((np.sin(θ)) ** 2)) * (
                (Γ(((ν * (np.sign(Δ))) - ωL))) + (Γ((ωL + (ν * (np.sign(Δ))))))
            )
            aux3 = (((np.exp(((0.0 + 4.0j) * (t * ωL)))) * aux0) + (4.0 * aux1)) - (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((f_func((-2.0 * (ν * (np.sign(Δ)))))) * aux2)
            )
            output = 0.25 * (
                (np.exp(((0.0 + -2.0j) * ((t * ωL) + ((np.sign(Δ)) * (Ω(t))))))) * aux3
            )
            return output

        def arr33(t):
            aux0 = ((1.0 + (np.cos(θ))) * (f_func(0.0))) + (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((-1.0 + (np.cos(θ))) * (f_func((2.0 * ωL))))
            )
            aux1 = (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((((-1.0 + (np.cos(θ))) ** 2)) * (f_func(0.0)))
            ) - ((f_func((-2.0 * ωL))) * (((np.sin(θ)) ** 2)))
            aux2 = (
                2.0
                * (
                    (((np.cos((0.5 * θ))) ** 2))
                    * (aux0 * (Γ((((-ν * (np.sign(Δ)))) - ωL))))
                )
            ) + (
                (np.exp(((0.0 + -2.0j) * (t * ωL))))
                * (aux1 * (Γ((ωL - (ν * (np.sign(Δ)))))))
            )
            output = 0.25 * aux2
            return output

        def arr34(t):
            aux0 = (np.exp(((0.0 + 4.0j) * (t * ωL)))) * (
                (-1.0 + (np.cos(θ)))
                * ((f_func(((2.0 * ωL) - (ν * (np.sign(Δ)))))) * (Γ((-ωL))))
            )
            aux1 = (f_func(((-ν * (np.sign(Δ)))))) * (
                ((1.0 + (np.cos(θ))) * (Γ((-ωL)))) + ((-1.0 + (np.cos(θ))) * (Γ(ωL)))
            )
            aux2 = (
                (1.0 + (np.cos(θ)))
                * ((f_func(((-2.0 * ωL) - (ν * (np.sign(Δ)))))) * (Γ(ωL)))
            ) + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * aux1)
            aux3 = (
                np.exp(((0.0 + -1.0j) * ((2.0 * (t * ωL)) + ((np.sign(Δ)) * (Ω(t))))))
            ) * ((np.sin(θ)) * (aux0 + aux2))
            output = -0.25 * aux3
            return output

        def arr41(t):
            aux0 = (
                ((-(np.exp(((0.0 + -2.0j) * (t * ωL)))) * (f_func((-2.0 * ωL)))))
                - (f_func(0.0))
            ) * (Γ(ωL))
            aux1 = (
                (f_func(0.0))
                + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * (f_func((2.0 * ωL))))
            ) * (Γ((-ωL)))
            output = 0.25 * ((((np.sin(θ)) ** 2)) * (aux0 - aux1))
            return output

        def arr42(t):
            aux0 = (-1.0 + (np.cos(θ))) * (
                (f_func(((2.0 * ωL) - (ν * (np.sign(Δ))))))
                * (Γ(((ν * (np.sign(Δ))) - ωL)))
            )
            aux1 = (1.0 + (np.cos(θ))) * (
                (f_func(((-2.0 * ωL) - (ν * (np.sign(Δ))))))
                * (Γ((ωL + (ν * (np.sign(Δ))))))
            )
            aux2 = ((-1.0 + (np.cos(θ))) * (Γ(((ν * (np.sign(Δ))) - ωL)))) + (
                (1.0 + (np.cos(θ))) * (Γ((ωL + (ν * (np.sign(Δ))))))
            )
            aux3 = aux1 + (
                (np.exp(((0.0 + 2.0j) * (t * ωL))))
                * ((f_func(((-ν * (np.sign(Δ)))))) * aux2)
            )
            aux4 = (
                np.exp(((0.0 + -1.0j) * ((2.0 * (t * ωL)) + ((np.sign(Δ)) * (Ω(t))))))
            ) * ((np.sin(θ)) * (((np.exp(((0.0 + 4.0j) * (t * ωL)))) * aux0) + aux3))
            output = -0.25 * aux4
            return output

        def arr43(t):
            aux0 = ((1.0 + (np.cos(θ))) * (Γ((((-ν * (np.sign(Δ)))) - ωL)))) + (
                (-1.0 + (np.cos(θ))) * (Γ((ωL - (ν * (np.sign(Δ))))))
            )
            aux1 = (-1.0 + (np.cos(θ))) * (
                (f_func(((-2.0 * ωL) + (ν * (np.sign(Δ))))))
                * (Γ((ωL - (ν * (np.sign(Δ))))))
            )
            aux2 = (
                (
                    -(np.exp(((0.0 + 2.0j) * (t * ωL))))
                    * ((f_func((ν * (np.sign(Δ))))) * aux0)
                )
            ) - aux1
            aux3 = (1.0 + (np.cos(θ))) * (
                (f_func(((2.0 * ωL) + (ν * (np.sign(Δ))))))
                * (Γ((((-ν * (np.sign(Δ)))) - ωL)))
            )
            aux4 = (
                np.exp(
                    (
                        ((0.0 + -2.0j) * (t * ωL))
                        + ((0.0 + 1.0j) * ((np.sign(Δ)) * (Ω(t))))
                    )
                )
            ) * ((np.sin(θ)) * (aux2 - ((np.exp(((0.0 + 4.0j) * (t * ωL)))) * aux3)))
            output = 0.25 * aux4
            return output

        def arr44(t):
            aux0 = (
                (f_func(0.0))
                + ((np.exp(((0.0 + 2.0j) * (t * ωL)))) * (f_func((2.0 * ωL))))
            ) * (Γ((-ωL)))
            aux1 = (
                (f_func(0.0))
                + ((np.exp(((0.0 + -2.0j) * (t * ωL)))) * (f_func((-2.0 * ωL))))
            ) * (Γ(ωL))
            output = 0.25 * ((((np.sin(θ)) ** 2)) * (aux0 + aux1))
            return output

        out = np.array(
            [
                [arr11(t), arr12(t), arr13(t), arr14(t)],
                [arr21(t), arr22(t), arr23(t), arr24(t)],
                [arr31(t), arr32(t), arr33(t), arr34(t)],
                [arr41(t), arr42(t), arr43(t), arr44(t)],
            ]
        )
        out = np.rollaxis(out, -1, 0)

        if basis_list is not None:
            eigen_op_mat_0 = self.eigenoperator_basis(t[0]).reshape(4, 4).T
            basis_mat = basis_list.copy().reshape(4, 4).T
            basis_mat_inv = np.linalg.inv(basis_mat)

            b_jk = np.einsum("ik,ij->jk", basis_mat_inv, eigen_op_mat_0)
            out = np.einsum("tij,ik,jl->tkl", out, b_jk, b_jk.conj())

        if mode == "herm":
            out = 1 / 2 * (out.swapaxes(1, 2).conj() + out)
        elif mode == "anti":
            out = 1 / 2 * (-out.swapaxes(1, 2).conj() + out)
        return out

    def k_jj_sch(self, t, basis_list, mode="herm"):
        k_jj_int = self.k_jj_int(t, mode=mode)

        prop_list = self.u_ad(t)

        eigen_op_basis_0 = self.eigenoperator_basis(
            t[0]
        )  # shape: (j,q,r) where j enumerates F_j=|j1><j2|
        basis_mat = basis_list.copy().reshape(4, 4).T
        basis_mat_inv = np.linalg.inv(basis_mat)

        # Propagate F_j(0) to F_j(t) = U(t) F_j(0) U^\dagger(t)
        basis_list_ad_int = np.einsum(
            "tij,njk,tkl->tnil",
            prop_list,
            eigen_op_basis_0,
            prop_list.conj().swapaxes(1, 2),
        ).reshape(t.size, 4, 2, 2)
        # shape: (t,j,q,r) where j enumerates F_j=|j1><j2|

        # Express F_j(t) = \sum_k b_jk A_k
        b_tjk = np.einsum(
            "kq,tjq->tjk", basis_mat_inv, basis_list_ad_int.reshape(t.size, 4, 4)
        )
        # shape: (t,j,k)

        # Transform k matrix like k_kk' = \sum_jj' b_jk k_jj' b_j'k'^*
        k_jj_sch = np.einsum(
            "tik,tij,tjl->tkl",
            b_tjk,
            k_jj_int,
            b_tjk.conj(),
        )
        # shape: (t,j,j')

        return k_jj_sch

    def u_ad(self, t):
        vec1 = self.vec1(t)
        vec2 = self.vec2(t)

        vec1_0, vec2_0 = vec1[:, 0], vec2[:, 0]

        dyn_phases = self.dyn_phases(t)

        u_ad = np.zeros(shape=(2, 2, t.size), dtype=complex)
        u_ad += np.einsum("it,j->ijt", vec1, vec1_0.conj()) * dyn_phases[0]
        u_ad += np.einsum("it,j->ijt", vec2, vec2_0.conj()) * dyn_phases[1]

        u_ad = np.rollaxis(u_ad, -1, 0)
        # Final shape: (t,i,j)

        return u_ad

    def μ(self, t):
        Ω = self.kwargs["dΩ_func"](t, self.kwargs)
        Δ = self.kwargs["dΔ_func"](t, self.kwargs)

        dΩ = self.kwargs["dΩ_func"].derivative(t, self.kwargs)
        dΔ = self.kwargs["dΔ_func"].derivative(t, self.kwargs)
        ν = self.ν(t)

        out = np.abs(Ω * dΔ - dΩ * Δ) / ν ** 3
        return out

    def liouvillian(self, t, basis_list, mode="sch"):
        supers = self.op_basis_to_supers(basis_list)
        if mode == "sch":
            k_jj = self.k_jj_sch(t, basis_list=basis_list, mode="herm")
        elif mode == "int":
            k_jj = self.k_jj_int(t, basis_list=basis_list, mode="herm")
        else:
            raise ValueError
        supers_t = [
            [qt.QobjEvo([[supers[i][j], k_jj[:, i, j]]], tlist=t) for i in range(4)]
            for j in range(4)
        ]
        liouvillian = sum(sum(x) for x in supers_t)
        return liouvillian

def sbe_steady_state(t, kwargs):
    ω0 = kwargs["ω0"]

    def Γ(ω):
        return kwargs["bcf_func"](ω, kwargs)

    def dΩ(t):
        return kwargs["dΩ_func"](t, kwargs)

    def arr11(t):
        output = (((Γ((-ω0))) * ((Γ((-ω0))) + (Γ(ω0)))) + (4.0 * (((dΩ(t)) ** 2)))) / (
            ((((Γ((-ω0))) + (Γ(ω0))) ** 2)) + (8.0 * (((dΩ(t)) ** 2)))
        )
        return output

    def arr12(t):
        output = ((0.0 + 2.0j) * (((Γ((-ω0))) - (Γ(ω0))) * (dΩ(t)))) / (
            ((((Γ((-ω0))) + (Γ(ω0))) ** 2)) + (8.0 * (((dΩ(t)) ** 2)))
        )
        return output

    def arr21(t):
        output = ((0.0 + -2.0j) * (((Γ((-ω0))) - (Γ(ω0))) * (dΩ(t)))) / (
            ((((Γ((-ω0))) + (Γ(ω0))) ** 2)) + (8.0 * (((dΩ(t)) ** 2)))
        )
        return output

    def arr22(t):
        output = (((Γ(ω0)) * ((Γ((-ω0))) + (Γ(ω0)))) + (4.0 * (((dΩ(t)) ** 2)))) / (
            ((((Γ((-ω0))) + (Γ(ω0))) ** 2)) + (8.0 * (((dΩ(t)) ** 2)))
        )
        return output

    out = np.array([[arr11(t), arr12(t)], [arr21(t), arr22(t)]])
    return out


def saturation_parameter(t, kwargs):
    Ω = kwargs["dΩ_func"](t, kwargs)
    Γ0 = kwargs["Γ0"]

    s = 1 - Γ0 ** 2 / (Γ0 ** 2 + 4 * Ω ** 2)
    return s
