import os
import sys
import inspect
#sys.path.insert(0, '..')
#sys.path.insert(0, './')

import numpy as np
import qutip as qt
#import bcf
import jtools.qutip_tools as qtools
import jtools.bcf_tools as bcf

def p_rep_matrix(kwargs):
    # out_1 is the P representation of relaxation coefficients Gamma in Table III
    # out_2 is the P representation of inhomogeneous terms gamma in Table IV
    # This is still general and in line with the paper
    """Return the tables that map bath rates to Bloch-equation coefficients."""
    out_1 = np.zeros(shape=(5, 5))
    out_2 = np.zeros(shape=(2, 4))
    s = np.sin(kwargs["θ1"])
    c = np.cos(kwargs["θ1"])

    out_1[0, 0] = (1 - c) / 4
    out_1[1, 0] = c * (c - 1) / 4
    out_1[2, 0] = (1 - c) ** 2 / 4
    out_1[3, 0] = 0
    out_1[4, 0] = s * (1 - c) / 4

    out_1[0, 1] = 0
    out_1[1, 1] = s ** 2 / 2
    out_1[2, 1] = s ** 2 / 2
    out_1[3, 1] = 0
    out_1[4, 1] = s * c / 2

    out_1[0, 2] = (1 + c) / 4
    out_1[1, 2] = c * (c + 1) / 4
    out_1[2, 2] = (1 + c) ** 2 / 4
    out_1[3, 2] = 0
    out_1[4, 2] = -s * (1 + c) / 4

    out_1[0, 3] = c ** 2
    out_1[1, 3] = c ** 2
    out_1[2, 3] = 0
    out_1[3, 3] = s * c
    out_1[4, 3] = 0

    out_1[0, 4] = s ** 2
    out_1[1, 4] = s ** 2
    out_1[2, 4] = 0
    out_1[3, 4] = -s * c
    out_1[4, 4] = 0

    out_2[0, 0] = s * (c - 1) / 4
    out_2[1, 0] = (1 - c) ** 2 / 4

    out_2[0, 1] = -s * c / 2
    out_2[1, 1] = s ** 2 / 2

    out_2[0, 2] = s * (c + 1) / 4
    out_2[1, 2] = (1 + c) ** 2 / 4

    out_2[0, 3] = s / 2
    out_2[1, 3] = 0

    return out_1, out_2


def gamma_p_vec(kwargs):
    """Return the symmetric and antisymmetric bath-rate vectors for the drive sidebands."""
    ω1, ν1, β = kwargs["ω1"], kwargs["ν1"], kwargs["β"]
    out1 = np.array([
        bcf.bcf_real(ω1 - ν1, kwargs) * (1 + np.exp(-β * (ω1 - ν1))),
        bcf.bcf_real(ω1, kwargs) * (1 + np.exp(-β * (ω1))),
        bcf.bcf_real(ω1 + ν1, kwargs) * (1 + np.exp(-β * (ω1 + ν1))),
        0, 0
    ])

    out2 = np.array([
        bcf.bcf_real(ω1 - ν1, kwargs) * (1 - np.exp(-β * (ω1 - ν1))) / 2,
        bcf.bcf_real(ω1, kwargs) * (1 - np.exp(-β * (ω1))) / 2,
        bcf.bcf_real(ω1 + ν1, kwargs) * (1 - np.exp(-β * (ω1 + ν1))) / 2,
        0
    ])

    return out1, out2


def d_gbe(kwargs):
    """Return the drift matrix and constant source vector of the generalized Bloch equation."""
    Δω1 = kwargs["Δω1"]
    ε1 = kwargs["ε1"]

    tab3, tab4 = p_rep_matrix(kwargs)
    vec3, vec4 = gamma_p_vec(kwargs)
    Γvec_gbe = tab3 @ vec3
    γvec_gbe = tab4 @ vec4

    Γx, Γy, Γz, Γxz, Γzx = Γvec_gbe
    γx, γz = γvec_gbe

    d_mat = np.array([[-Γx, -Δω1, Γxz], [Δω1, -Γy, -ε1], [Γzx, ε1, -Γz]])
    d_vec = 2 * np.array([γx, 0, γz])

    return d_mat, d_vec

def c_mat_gbe(kwargs):
    """Build the generalized Bloch-equation coefficient matrix in the Pauli basis."""
    Δω1 = kwargs["Δω1"]
    ε1 = kwargs["ε1"]

    tab3, tab4 = p_rep_matrix(kwargs)
    vec3, vec4 = gamma_p_vec(kwargs)
    Γvec_gbe = tab3 @ vec3
    γvec_gbe = tab4 @ vec4

    Γx, Γy, Γz, Γxz, Γzx = Γvec_gbe
    γx, γz = γvec_gbe

    c_mat = np.array([[(-Γx + Γy + Γz) / 4, -1j * γz / 2, (Γxz + Γzx) / 4, 0],
                      [1j * γz / 2, (Γx - Γy + Γz) / 4, -1j * γx / 2, 1j * (Γxz - Γzx) / 2],
                      [(Γxz + Γzx) / 4, 1j * γx / 2, (Γx + Γy - Γz) / 4, 0],
                      [0, 0, 0, 0]])
    return c_mat


def l_gbe(kwargs):
    """Build the generalized Bloch-equation Liouvillian in the rotating frame."""
    Δω1 = kwargs["Δω1"]
    ε1 = kwargs["ε1"]

    c_mat = c_mat_gbe(kwargs)
    out = 0
    for i, pi in enumerate(qtools.pauli_list_0):
        for j, pj in enumerate(qtools.pauli_list_0):
            out += c_mat[j, i] * qtools.lindblad_dissipator(pi, pj)

    h_gbe = Δω1 * qt.sigmaz() /2 + ε1 * qt.sigmax() / 2
    out += -1.0j * (qt.spre(h_gbe) - qt.spost(h_gbe))
    return out


def gbe_eigenvectors(kwargs):
    """Return the two driven-system kets associated with the mixing angle."""
    θ1 = kwargs["θ1"]
    v1 = qt.Qobj([[np.cos(θ1 / 2), np.sin(θ1 / 2)]]).dag()
    v2 = qt.Qobj([[-np.sin(θ1 / 2), np.cos(θ1 / 2)]]).dag()

    return v1, v2


def gbe_f_list(kwargs):
    """Return the dressed transition, population difference, and identity operators."""
    v1, v2 = gbe_eigenvectors(kwargs)
    F12 = v1 * v2.dag()
    F21 = v2 * v1.dag()
    Fz = -(v2 * v2.dag() - v1 * v1.dag()) / np.sqrt(2)
    F0 = (v2 * v2.dag() + v1 * v1.dag()) / np.sqrt(2)
    return F12, F21, Fz, F0


def l_sbe(kwargs):
    """Return the standard Bloch-equation Liouvillian, Hamiltonian, and collapse operators."""
    ω0 = kwargs["ω0"]
    ε1 = kwargs["ε1"]
    Δω1 = kwargs["Δω1"]

    bcf_func = kwargs.get("bcf_func", bcf.bcf_real)

    h_sbe = Δω1 * qt.sigmaz() / 2 + ε1 * qt.sigmax() / 2
    out = -1.0j * (qt.spre(h_sbe) - qt.spost(h_sbe))

    Γ_plus = bcf_func(ω0, kwargs)
    Γ_minus = bcf_func(-ω0, kwargs)
    out += qtools.lindblad_dissipator(qt.sigmam(), qt.sigmam()) * Γ_plus
    out += qtools.lindblad_dissipator(qt.sigmap(), qt.sigmap()) * Γ_minus

    c_ops = [np.sqrt(Γ_plus) * qt.sigmam(), np.sqrt(Γ_minus) * qt.sigmap()]

    return out, h_sbe, c_ops


def c_mat_cbe(kwargs, bcf_imag=False):
    """Build the CBE coefficient matrix from the drive sideband correlations."""
    θ1 = kwargs["θ1"]
    ω1 = kwargs["ω1"]
    ν1 = kwargs["ν1"]
    Δω1 = kwargs["Δω1"]
    σΔ = np.sign(Δω1)

    Γmm = bcf.bcf_real(-ω1 - σΔ * ν1, kwargs)
    Γm0 = bcf.bcf_real(-ω1, kwargs)
    Γmp = bcf.bcf_real(-ω1 + σΔ * ν1, kwargs)

    Γpm = bcf.bcf_real(ω1 - σΔ * ν1, kwargs)
    Γp0 = bcf.bcf_real(ω1, kwargs)
    Γpp = bcf.bcf_real(ω1 + σΔ * ν1, kwargs)
    if bcf_imag:
        imag_fac = 1
        Γmm += bcf.bcf_imag(-ω1 - σΔ * ν1, kwargs) * imag_fac
        Γm0 += bcf.bcf_imag(-ω1, kwargs) * imag_fac
        Γmp += bcf.bcf_imag(-ω1 + σΔ * ν1, kwargs) * imag_fac

        Γpm += bcf.bcf_imag(ω1 - σΔ * ν1, kwargs) * imag_fac
        Γp0 += bcf.bcf_imag(ω1, kwargs) * imag_fac
        Γpp += bcf.bcf_imag(ω1 + σΔ * ν1, kwargs) * imag_fac

    out = np.zeros(shape=(4, 4), dtype=complex)
    out[0, 0] = 1 / 16 * np.exp(-2j * θ1) * ((1 + np.exp(1j * θ1)) ** 4 * Γmm + (-1 + np.exp(1j * θ1)) ** 4 * Γpm)
    out[0, 1] = -1 / 4 * np.sin(θ1) ** 2 * (Γmp + Γpp)
    out[0, 2] = np.sin(θ1) * ((1 + np.cos(θ1)) * Γm0 + (-1 + np.cos(θ1)) * Γp0) / np.sqrt(2) / 2
    out[1, 0] = -1 / 4 * np.sin(θ1) ** 2 * (Γpm + Γmm)
    out[1, 1] = 1 / 16 * np.exp(-2j * θ1) * ((1 + np.exp(1j * θ1)) ** 4 * Γpp + (-1 + np.exp(1j * θ1)) ** 4 * Γmp)
    out[1, 2] = np.sin(θ1) * ((-1 + np.cos(θ1)) * Γm0 + (1 + np.cos(θ1)) * Γp0) / np.sqrt(2) / 2
    out[2, 0] = np.sin(θ1) * ((1 + np.cos(θ1)) * Γmm + (-1 + np.cos(θ1)) * Γpm) / np.sqrt(2) / 2
    out[2, 1] = np.sin(θ1) * ((-1 + np.cos(θ1)) * Γmp + (1 + np.cos(θ1)) * Γpp) / np.sqrt(2) / 2
    out[2, 2] = 1 / 2 * np.sin(θ1) ** 2 * (Γp0 + Γm0)

    return out

