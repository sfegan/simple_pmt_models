import numpy as np
import scipy.stats as ss

def _shorten_and_flip_pmf(q, qsummax=0.9999999999):
    return np.flipud(q[0:min(np.count_nonzero(np.cumsum(q)<qsummax)+1,len(q))])

def _cascade_pmf(q, Fp, p0=0):
    return np.polyval(q, Fp), np.polyval(q, p0)

def _rebin(p, binsize):
    return np.diff(np.interp(np.arange(0,len(p),binsize),
        np.maximum(np.arange(len(p)+1)-0.5, 0), np.append(0,np.cumsum(p))))


class CascadedPMT:
    """Calculate the spectrum of a PMT using a cascaded, multistage, Poisson
    model including photo-electron statistics and Gaussian noise. The first
    stage of the PMT amplifier can include a low-charge, half-Gaussian
    population. See Fegan (2022).

    Parameters
    ----------
    nstage : int
        Number of amplification stages.

    npmf : int
        Number of points to compute in the spectrum. Should be chosen large
        enough to ensure that the probability distribution is well contained
        in spectrum, otherwise cyclic leakage will occur.

    suppress_zero : bool, optional
        Suppress events that result in zero output electrons being produced
        after amplification. Default is False.

    electrons_per_dc : float, optional
        Enables rebinning of the output spectrum with a given number of
        electrons per digital count. The value of electrons_per_dc must be
        greater than interim_rebin_factor for it to have any effect.

    interim_rebin_nstage : int, optional
        Specify stage after which to apply interim rebinning if non-zero.
        The value must be less than or equal to nstage-1. Interim
        rebinning can yield a significant reduction in computation by allowing
        npmf to be reduced (it can normally be reduced by a factor of
        1/interim_rebin_factor, if care is taken).

    interim_rebin_factor : float, optional
        Size of bins to apply in interim rebinning. Must be greater than 1.0
        to have an effect. Default is 0.
    """
    def __init__(self, nstage, npmf, suppress_zero=False, electrons_per_dc=None,
                 interim_rebin_nstage=None, interim_rebin_factor=0):
        self.nstage = nstage
        self.npmf = npmf
        self.suppress_zero = suppress_zero
        self.electrons_per_dc = electrons_per_dc

        if interim_rebin_nstage is not None and interim_rebin_nstage > 0 and interim_rebin_factor > 1.0:
            assert interim_rebin_nstage <= nstage - 1
            self.interim_rebin_nstage = interim_rebin_nstage
            self.interim_rebin_factor = interim_rebin_factor
        else:
            self.interim_rebin_nstage = 0
            self.interim_rebin_factor = 1.0

        self.x = np.arange(npmf + 1)
        self.k = 2 * np.pi * np.arange(npmf // 2 + 1) / npmf

        # Initialize Fourier transform of PMF to that of unit impulse (false anode / Kronecker delta)
        self.Fp_iv = np.cos(self.k) - 1j * np.sin(self.k)
        self.p0_iv = 0

        # Cached stage components
        self.clear_cache()

    def clear_cache(self):
        """Clear all cached stage and component calculations."""
        self._cached_lambda_2K = None
        self._cached_Fp_2K = None
        self._cached_p0_2K = None

        self._cached_key_stage_1 = None
        self._cached_q_stage_1 = None

        self._cached_key_stage_0 = None
        self._cached_q_stage_0 = None

        self._cached_key_noise = None
        self._cached_noise_factor = None

    def _get_cascade_stages_2K(self, lambda_2K):
        """Calculate or retrieve cached response of stages 2..K from initialization vector."""
        if lambda_2K == self._cached_lambda_2K:
            return self._cached_Fp_2K, self._cached_p0_2K

        q = _shorten_and_flip_pmf(ss.poisson.pmf(self.x[:-1], lambda_2K))
        Fp, p0 = self.Fp_iv, self.p0_iv

        if self.interim_rebin_nstage > 0:
            # Apply interim rebinning by calculating response of "interim_rebin_nstage"
            # final stages, and rebinning to give PMF in units of "interim_rebin_factor"
            Fp_temp = Fp
            for _ in range(self.interim_rebin_nstage):
                Fp_temp, _ = _cascade_pmf(q, Fp_temp)
            p = _rebin(np.fft.irfft(Fp_temp, n=self.npmf), self.interim_rebin_factor)
            Fp, p0 = _cascade_pmf(_shorten_and_flip_pmf(p, qsummax=0.99999999), Fp, p0)

        for _ in range(self.nstage - 1 - self.interim_rebin_nstage):
            Fp, p0 = _cascade_pmf(q, Fp, p0)

        self._cached_lambda_2K = lambda_2K
        self._cached_Fp_2K = Fp
        self._cached_p0_2K = p0
        return Fp, p0

    def _get_pmf_stage_1(self, lambda_1_hi, p_1_lo, sigma_1_lo):
        """Calculate or retrieve cached PMF polynomial for stage 1."""
        key = (lambda_1_hi, p_1_lo, sigma_1_lo)
        if key == self._cached_key_stage_1:
            return self._cached_q_stage_1

        q = ss.poisson.pmf(self.x[:-1], lambda_1_hi)
        if p_1_lo is not None and p_1_lo > 0 and sigma_1_lo > 0:
            q_lo = np.diff(ss.norm.cdf(np.maximum(self.x - 0.5, 0), loc=0, scale=sigma_1_lo)) / 0.5
            q = min(p_1_lo, 1.0) * q_lo + max(1 - p_1_lo, 0) * q

        q_stage_1 = _shorten_and_flip_pmf(q)
        self._cached_key_stage_1 = key
        self._cached_q_stage_1 = q_stage_1
        return q_stage_1

    def _get_pmf_stage_0(self, lambda_0):
        """Calculate or retrieve cached PMF polynomial for stage 0 (photocathode)."""
        if lambda_0 == self._cached_key_stage_0:
            return self._cached_q_stage_0

        q_stage_0 = _shorten_and_flip_pmf(ss.poisson.pmf(self.x[:-1], lambda_0))
        self._cached_key_stage_0 = lambda_0
        self._cached_q_stage_0 = q_stage_0
        return q_stage_0

    def _get_noise_factor(self, e0, sigma_e):
        """Calculate or retrieve cached Fourier noise factor."""
        key = (e0, sigma_e)
        if key == self._cached_key_noise:
            return self._cached_noise_factor

        if sigma_e is not None and sigma_e > 0:
            noise_scale = 1.0
            if self.electrons_per_dc is not None and self.electrons_per_dc > self.interim_rebin_factor:
                noise_scale = self.electrons_per_dc / self.interim_rebin_factor
            s_e = sigma_e * noise_scale
            m_e = e0 * noise_scale
            factor = np.exp(-0.5 * self.k**2 * (s_e**2)) * (np.cos(self.k * m_e) - 1j * np.sin(self.k * m_e))
        else:
            factor = None

        self._cached_key_noise = key
        self._cached_noise_factor = factor
        return factor

    def spectrum(self, lambda_2K, lambda_1_hi, lambda_0=None,
                 p_1_lo=None, sigma_1_lo=0, e0=0, sigma_e=None):
        """Calculate the spectrum of the PMT.

        Parameters
        ----------
        lambda_2K : float
            Mean of the Poisson distribution for amplification stages 2..K

        lambda_1_hi : float
            Mean of the Poisson distribution for the (high-charge component
            of the) first amplification stage. Value must be in range [0, inf]

        lambda_0 : float, optional
            Mean of Poisson distribution for photo-cathode, or None if
            photo-cathode is not to be included in model

        p_1_lo : float, optional
            Probability of PE being amplified by low-charge component of 1st
            stage. Value must be in range [0, 1]

        sigma_1_lo : float, optional
            Width of the zero-centered Gaussian describing the low-charge
            component of the 1st stage

        e0 : float, optional
            Mean offset of the additive Gaussian noise. In electrons when
            electrons_per_dc is None, otherwise in digital counts.

        sigma_e : float, optional
            Standard deviation of the additive Gaussian noise. In electrons
            when electrons_per_dc is None, otherwise in digital counts. Set to
            None or a non-positive value to disable Gaussian noise.
        """
        # Calculate response of stages 2..K (cached if lambda_2K is unchanged)
        Fp, p0 = self._get_cascade_stages_2K(lambda_2K)

        # Stage 1 PMF & cascade (PMF cached if stage 1 parameters unchanged)
        q1 = self._get_pmf_stage_1(lambda_1_hi, p_1_lo, sigma_1_lo)
        Fp, p0 = _cascade_pmf(q1, Fp, p0)

        # Apply suppression of zero-charge events if desired
        if self.suppress_zero:
            Fp = (Fp - p0) / (1 - p0)

        # Photocathode PMF & cascade (PMF cached if lambda_0 unchanged)
        if lambda_0 is not None and lambda_0 >= 0:
            q0 = self._get_pmf_stage_0(lambda_0)
            Fp, _ = _cascade_pmf(q0, Fp)

        # Add Gaussian electronics noise (noise factor cached if e0, sigma_e unchanged)
        noise_factor = self._get_noise_factor(e0, sigma_e)
        if noise_factor is not None:
            Fp = Fp * noise_factor

        # Transform PMF back from Fourier space
        p = np.fft.irfft(Fp, n=self.npmf)

        if self.electrons_per_dc is not None and self.electrons_per_dc > self.interim_rebin_factor:
            p = _rebin(p, self.electrons_per_dc / self.interim_rebin_factor)

        return p

    def gain_and_resolution(self, p):
        """Calculate the gain and resolution of the PMT from the output spectrum.

        Parameters
        ----------
        p : array_like
            Output spectrum of the PMT, as returned by `spectrum()`

        Returns
        -------
        gain : float
            Gain of the PMT, in electrons per photo-electron

        resolution : float
            Resolution of the PMT, defined as sigma / mu, where mu is the mean
            and sigma is the standard deviation of the output spectrum.
        """
        if (self.electrons_per_dc is not None and self.electrons_per_dc > 1.0) or self.interim_rebin_factor > 1.0:
            x = np.arange(0.5,len(p))
        else:
            x = np.arange(len(p))

        norm = np.sum(p)
        gain = np.dot(x,p)/norm
        sigma = np.sqrt(np.dot((x-gain)**2,p))/norm
        return gain, sigma/gain

    def __call__(self, *args, **kwargs):
        return self.spectrum(*args, **kwargs)


# Alias for CascadedPMT
CascadedPMTModel = CascadedPMT


def cascaded_pmt_spectrum(lambda_2K, lambda_1_hi, nstage, npmf, lambda_0=None,
                            p_1_lo=None, sigma_1_lo=0, e0=0, sigma_e=None,
                            suppress_zero=False, electrons_per_dc=None,
                            interim_rebin_nstage=None, interim_rebin_factor=0):
    """Calculate the spectrum of a PMT using a cascaded, multistage, Poisson
    model including photo-electron statistics and Gaussian noise. The first
    stage of the PMT amplifier can include a low-charge, half-Gaussian
    population. See Fegan (2022).
    """
    model = CascadedPMT(nstage=nstage, npmf=npmf, suppress_zero=suppress_zero,
                        electrons_per_dc=electrons_per_dc,
                        interim_rebin_nstage=interim_rebin_nstage,
                        interim_rebin_factor=interim_rebin_factor)
    return model.spectrum(lambda_2K=lambda_2K, lambda_1_hi=lambda_1_hi,
                          lambda_0=lambda_0, p_1_lo=p_1_lo,
                          sigma_1_lo=sigma_1_lo, e0=e0, sigma_e=sigma_e)
