import numpy as np
from scipy.integrate import quad
from scipy.fftpack import hilbert
from scipy.interpolate import interp1d
import warnings

def _bose_einstein(ω, kwargs):
    β = kwargs["β"]
    if β == np.inf:
        return -np.heaviside(-ω, 1.0)
    if ω == 0:
        return 1.0
    else:
        return 1/(np.exp(β*ω)-1)

_bose_einstein_vec = np.vectorize(_bose_einstein)

def bose_einstein(ω, kwargs):
    if isinstance(ω, (int, float, complex, np.int_)):
        return _bose_einstein(ω, kwargs)
    elif isinstance(ω, (list, np.ndarray)):
        return _bose_einstein_vec(ω, kwargs)
    else:
        print(f"Type: {type(ω)}")
        raise TypeError

def bcf_real(ω, kwargs):
    Γ0 = kwargs["Γ0"]
    ω0 = kwargs["ω0"]
    ωc = kwargs["ωc"]
    out = Γ0 * (ω / ω0) **3 * np.exp(-np.abs(ω)/ωc) * (1 + bose_einstein(ω, kwargs)) / (1 + bose_einstein(ω0, kwargs))
    return out

def bcf_imag(omega, kwargs, n_points=1000, co_factor=10):
    ωc = kwargs["ωc"]
    ω_list = np.linspace(-co_factor * ωc, co_factor * ωc, n_points)
    real = bcf_real(ω_list, kwargs)
    imag = hilbert(real)
    f = interp1d(ω_list, imag)
    out = f(omega)
    if isinstance(omega, (int, float)):
        return float(out)
    elif isinstance(omega, (list, np.ndarray)):
        return out
    else:
        raise TypeError

def bcf_matrix(fs, kwargs):
    bcf_real_list = bcf_real(fs, kwargs)
    bcf_imag_list = np.array([bcf_imag(x, kwargs) for x in fs])
    return np.full((fs.size, fs.size), bcf_real_list + 1j*bcf_imag_list)

def _bcf_imag(omega, kwargs, verbose=0, tol=1e-10):
    raise DeprecationWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        int_1 = quad(lambda x: bcf_real(x, kwargs) / (x - omega), -np.inf, omega - 1)
        int_2 = quad(bcf_real, omega - 1, omega + 1, weight="cauchy", wvar=omega, args=kwargs)
        int_3 = quad(lambda x: bcf_real(x, kwargs) / (x - omega), omega + 1, np.inf)
    error = int_1[1] + int_2[1] + int_3[1]
    out = int_1[0] + int_2[0] + int_3[0]
    cut_off = None
    #if out == 0.0 and error == 0.0 and omega < 0:
    #    cut_off = np.log(1 + 1 / tol) / kwargs["beta"]
    #    int_3 = quad(lambda x: bcf_real(x, kwargs) / (x - omega), -cut_off, np.inf)
    #    error = int_3[1]
    #    out = int_3[0]
    if verbose > 0:
        print("cut off: ", cut_off)
        print("integral values: \t{i1}, \t{i2}, \t{i3}".format(i1=int_1[0], i2=int_2[0], i3=int_3[0]))
        print("Error values: \t\t{e1}, \t{e2}, \t{e3}".format(e1=int_1[1], e2=int_2[1], e3=int_3[1]))
    return out

def bcf_0k_constant(ω, kwargs):
    return kwargs["Γ0"] * np.heaviside(ω, 1)