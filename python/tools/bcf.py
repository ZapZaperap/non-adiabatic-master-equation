"""Bath-correlation helpers with the NAME Hilbert-transform convention."""

import numpy as np
from scipy.fftpack import hilbert
from scipy.interpolate import interp1d

from jtools.bcf_tools import bcf_0k_constant, bcf_real, bose_einstein

__all__ = ["bcf_0k_constant", "bcf_imag", "bcf_matrix", "bcf_real", "bose_einstein"]

def bcf_imag(omega, kwargs, n_points=1000, co_factor=10):
    """Interpolate the real Hilbert transform using the NAME sign convention."""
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
    """Return one row of complex bath correlations for each input frequency."""
    bcf_real_list = bcf_real(fs, kwargs)
    bcf_imag_list = np.array([bcf_imag(x, kwargs) for x in fs])
    return np.full((fs.size, fs.size), bcf_real_list + 1j*bcf_imag_list)

def _bcf_imag(omega, kwargs, verbose=0, tol=1e-10):
    raise DeprecationWarning
