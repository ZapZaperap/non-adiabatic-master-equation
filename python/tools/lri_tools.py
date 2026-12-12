import numpy as np
import qutip as qt
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import scipy.integrate as scintegrate

from numpy.fft import fft, fft2, ifft2, ifft, fftfreq, fftshift, ifftshift
from scipy.signal import stft


def lorentzian_spectral_density(ω, λ, Δ):
    """Evaluate a Lorentzian centered at Δ with half-width λ and peak value 1/2."""
    Γ = 1
    # λ = kwargs["λ"]
    # Δ = kwargs["Δ"]
    return Γ * λ ** 2 / (2 * ((ω - Δ) ** 2 + λ ** 2))


lorentzian_spectral_density = np.vectorize(lorentzian_spectral_density, excluded=[1])


def h_TLS_qt(t, kwargs=None, **parameters):
    """Return the driven TLS Hamiltonian from the detuning and drive callables."""
    kwargs = parameters if kwargs is None else kwargs
    Δ = kwargs["Δ_func"](t, kwargs)
    Ω = kwargs["Ω_func"](t, kwargs)
    out = Δ * qt.sigmaz() + Ω * qt.sigmax()
    if isinstance(t, (list, np.ndarray)):
        return out
    return qt.Qobj(out)


h_TLS = np.vectorize(h_TLS_qt, excluded=[1])


def Ω_lz(t, kwargs):
    """Return the constant transverse coefficient for the Landau–Zener Hamiltonian."""
    Ω0 = kwargs["Ω0"]
    return Ω0 / 2


Ω_lz = np.vectorize(Ω_lz, excluded=[1])


def Δ_lz(t, kwargs):
    """Return the longitudinal Landau–Zener coefficient νt/2."""
    ν = kwargs["ν"]
    return ν * t / 2


Δ_lz = np.vectorize(Δ_lz, excluded=[1])


def Ω_shaped_pulse(t, kwargs):
    """Return the sinusoidal-squared transverse pulse with amplitude Ω0."""
    Ω0 = kwargs["Ω0"]
    ωc = kwargs["ωc"]
    return Ω0 * np.sin(ωc * t) ** 2


Ω_shaped_pulse = np.vectorize(Ω_shaped_pulse, excluded=[1])


def Δ_shaped_pulse(t, kwargs):
    """Return the constant detuning of the shaped pulse."""
    Δ = kwargs["Δ"]
    return Δ


Δ_shaped_pulse = np.vectorize(Δ_shaped_pulse, excluded=[1])


def lri_dgl(t, y, kwargs):
    """Return the two invariant-angle derivatives for an ODE solver."""
    η = y[0]
    ζ = y[1]

    Δ = kwargs["Δ_func"](t, kwargs)
    Ω = kwargs["Ω_func"](t, kwargs)

    dη = np.sin(ζ) * Ω
    dζ = -2 * (Δ - np.cos(ζ) / np.tan(2 * η) * Ω)

    return np.array([dη, dζ])


def lri_phases(η, ζ, t_list, kwargs):
    """Integrate the two invariant phases over the supplied times, starting from zero."""
    Δ = kwargs["Δ_func"](t_list, kwargs)
    Ω = kwargs["Ω_func"](t_list, kwargs)

    dζ = np.gradient(ζ, t_list)
    dη = np.gradient(η, t_list)

    dα_1 = -dζ * np.cos(η) ** 2 - Δ * np.cos(2 * η) - Ω * np.cos(ζ) * np.sin(2 * η)
    dα_2 = -dζ * np.sin(η) ** 2 + Δ * np.cos(2 * η) + Ω * np.cos(ζ) * np.sin(2 * η)

    α_1 = scintegrate.cumulative_trapezoid(dα_1, t_list, initial=0)
    α_2 = scintegrate.cumulative_trapezoid(dα_2, t_list, initial=0)
    return α_1, α_2


def instantaneous_αy(η, ζ, t_list, kwargs):
    """Return the four transition frequencies and three phase derivatives for y coupling."""
    Δ = kwargs["Δ_func"](t_list, kwargs)
    Ω = kwargs["Ω_func"](t_list, kwargs)

    dζ = np.gradient(ζ, t_list)
    dη = np.gradient(η, t_list)

    dα_1 = -dζ * np.cos(η) ** 2 - Δ * np.cos(2 * η) - Ω * np.cos(ζ) * np.sin(2 * η)
    dα_2 = -dζ * np.sin(η) ** 2 + Δ * np.cos(2 * η) + Ω * np.cos(ζ) * np.sin(2 * η)

    dϕ12 = (
        np.cos(2 * η)
        * (-dζ / np.sin(ζ) ** 2 + 2 * np.tan(2 * η) / np.tan(ζ) * dη)
        / (np.cos(2 * η) ** 2 + 1 / np.tan(ζ) ** 2)
    )
    dϕ12 = np.nan_to_num(dϕ12)

    α_11 = 0 * t_list
    α_12 = dα_2 - dα_1 + dϕ12
    α_21 = -α_12
    α_22 = 0 * t_list

    r = 1

    return α_11 / r, α_12 / r, α_21 / r, α_22 / r, dϕ12, dα_1, dα_2


def instantaneous_αx(η, ζ, t_list, kwargs):
    """Return the four transition frequencies and three phase derivatives for x coupling."""
    Δ = kwargs["Δ_func"](t_list, kwargs)
    Ω = kwargs["Ω_func"](t_list, kwargs)

    dζ = np.gradient(ζ, t_list)
    dη = np.gradient(η, t_list)

    dα_1 = -dζ * np.cos(η) ** 2 - Δ * np.cos(2 * η) - Ω * np.cos(ζ) * np.sin(2 * η)
    dα_2 = -dζ * np.sin(η) ** 2 + Δ * np.cos(2 * η) + Ω * np.cos(ζ) * np.sin(2 * η)

    dϕ12 = (
        4
        * (np.cos(2 * η) * dζ + np.sin(2 * ζ) * np.sin(2 * η) * dη)
        / (-3 + np.cos(2 * ζ) - 2 * np.cos(ζ) ** 2 * np.cos(4 * η))
    )

    α_11 = 0 * t_list
    α_12 = dα_2 - dα_1 + dϕ12
    α_21 = -α_12
    α_22 = 0 * t_list

    r = 1

    return α_11 / r, α_12 / r, α_21 / r, α_22 / r, dϕ12, dα_1, dα_2


def psi_1_lri(η, ζ):
    """Construct the first normalized invariant eigenket from the two angles."""
    return qt.Qobj(np.array([np.cos(η) * np.exp(1j * ζ), np.sin(η)]))


def psi_2_lri(η, ζ):
    """Construct the second normalized invariant eigenket from the two angles."""
    return qt.Qobj(np.array([np.sin(η) * np.exp(1j * ζ), -np.cos(η)]))


def lri_basis(η, ζ):
    """Return the ordered pair of invariant eigenkets."""
    psi_1 = psi_1_lri(η, ζ)
    psi_2 = psi_2_lri(η, ζ)

    return psi_1, psi_2


def state_list_lri(psi_0, η_sol, ζ_sol, t_list, kwargs):
    """Propagate an initial ket from the first time through the invariant basis."""
    α_1_sol, α_2_sol = lri_phases(η_sol, ζ_sol, t_list, kwargs)
    psi_1, psi_2 = lri_basis(η_sol[0], ζ_sol[0])
    c1, c2 = psi_1.overlap(psi_0), psi_2.overlap(psi_0)

    out = []
    for η, ζ, α_1, α_2 in zip(η_sol, ζ_sol, α_1_sol, α_2_sol):
        psi_1, psi_2 = lri_basis(η, ζ)
        out.append(c1 * psi_1 * np.exp(1j * α_1) + c2 * psi_2 * np.exp(1j * α_2))

    return out


def u_list_lri(η_sol, ζ_sol, t_list, kwargs):
    """Return the invariant-basis propagator from the first time to each sample."""
    α_1_sol, α_2_sol = lri_phases(η_sol, ζ_sol, t_list, kwargs)
    psi_1_0, psi_2_0 = lri_basis(η_sol[0], ζ_sol[0])

    out = []
    for η, ζ, α_1, α_2 in zip(η_sol, ζ_sol, α_1_sol, α_2_sol):
        psi_1_t, psi_2_t = lri_basis(η, ζ)
        u = psi_1_t * psi_1_0.dag() * np.exp(1j * α_1)
        u += psi_2_t * psi_2_0.dag() * np.exp(1j * α_2)
        out.append(u)

    return out


def Σ_lri_list(η_sol, ζ_sol, t_list, kwargs):
    """Return the four time-dependent outer-product series in 11, 12, 21, 22 order."""
    α_1_sol, α_2_sol = lri_phases(η_sol, ζ_sol, t_list, kwargs)
    psi_1_list = [
        np.exp(1j * α_1) * psi_1_lri(η, ζ) for η, ζ, α_1 in zip(η_sol, ζ_sol, α_1_sol)
    ]
    psi_2_list = [
        np.exp(1j * α_2) * psi_2_lri(η, ζ) for η, ζ, α_2 in zip(η_sol, ζ_sol, α_2_sol)
    ]
    Σ_11_list = [x * y.dag() for x, y in zip(psi_1_list, psi_1_list)]
    Σ_12_list = [x * y.dag() for x, y in zip(psi_1_list, psi_2_list)]
    Σ_21_list = [x * y.dag() for x, y in zip(psi_2_list, psi_1_list)]
    Σ_22_list = [x * y.dag() for x, y in zip(psi_2_list, psi_2_list)]
    return Σ_11_list, Σ_12_list, Σ_21_list, Σ_22_list


def ξx_lri_list(η_sol, ζ_sol):
    """Return the four x-coupling amplitude series in 11, 12, 21, 22 order."""
    ξ_11 = np.sin(2 * η_sol) * np.cos(ζ_sol)
    ξ_22 = ξ_11
    ξ_12 = np.sqrt(1 - np.sin(2 * η_sol) ** 2 * np.cos(ζ_sol) ** 2)
    ξ_21 = ξ_12
    return ξ_11, ξ_12, ξ_21, ξ_22


def ξy_lri_list(η_sol, ζ_sol):
    """Return the four y-coupling amplitude series in 11, 12, 21, 22 order."""
    ξ_11 = np.sin(2 * η_sol) * np.sin(ζ_sol)
    ξ_22 = ξ_11
    ξ_12 = np.sqrt(1 - np.sin(2 * η_sol) ** 2 * np.sin(ζ_sol) ** 2)
    ξ_21 = ξ_12
    return ξ_11, ξ_12, ξ_21, ξ_22


def ζη_adiabatic(t_list, kwargs):
    """Return the adiabatic angles as an ordered pair (ζ, η)."""
    Δ, Ω = kwargs["Δ_func"](t_list, kwargs), kwargs["Ω_func"](t_list, kwargs)
    rabi = np.sqrt(Δ ** 2 + Ω ** 2)
    ζ = np.zeros_like(t_list)
    η = np.arccos(-1 / np.sqrt(2) * np.sqrt((rabi - Δ) / rabi))
    return ζ, η


def expand_op(op, basis):
    """Return an operator's coefficients in a Hilbert–Schmidt orthogonal basis."""
    return np.array([(op * x.dag()).tr() / ((x * x.dag()).tr()) for x in basis])
