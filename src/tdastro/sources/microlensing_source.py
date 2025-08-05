from tdastro.sources.lightcurve_source import LightcurveSource  # Source model
from tdastro.sources.physical_model import BandfluxModel  # Source model built from function

import VBMicrolensing

class MicrolensingSource(BandfluxModel):
    """The base model for microlenisng sources.
    
    This model is a pure Paczynski/point-source point-lens (PSPL)
    model, without any additional effects. They can be added later.

    At the moment no values are parametrized, but they can be
    in the future.
    Values that should be parametrized are:
    * lens_mass (M_L)
    * lens_distance (D_L)
    * source_distance (D_S)
    * relative_proper_motion (mu_rel, mu_LS)
    * source_radius (R_S)

    Parameters
    ----------
    t_0 : float
        The time of the peak, in days.
    u_0 : float
        Impact parameter, distance from the source at time
        of peak in Einstein radii.
    t_E : float
        Einstein timescale, in days.
    source_fluxes: dictionary
        A dictionary with the fluxes of the source that's being microlensed.
    **kwargs : dict, optional
        Any additional keyword arguments.
    """

    def __init__(
            self,
            t_0,
            u_0,
            t_E,
            source_fluxes,
            **kwargs
    ):
        super().__init__(**kwargs)
        self.add_parameter("t_0", value=t_0)
        self.add_parameter("u_0", value=u_0)
        self.add_parameter("t_E", value=t_E)
        for flt, source_flux in source_fluxes.items():
            self.add_parameter(f"source_flux_{flt}", value=source_flux)

    def compute_bandflux(self, times, filters, state, rng_info=None):
        params = self.get_local_params(state)

        VBM = VBMicrolensing.VBMicrolensing()

        # Array of parameters
        # Note that VBMicrolensing requires some parameters
        # in log space, as per example:
        # https://github.com/valboz/VBMicrolensing/blob/main/docs/python/LightCurves.md
        pr = [np.log(params["u_0"]),
              np.log(params["t_E"]),
              params["t_0"]]

        # Calculates the PSPL magnification at different times with parameters in pr
        # Attention: VBMicrolensing assumes that times is an np.array or a list.
        results = VBM.PSPLLightCurve(pr, times)

        # array of magnifications at each time in time_stamp
        magnifications = np.asarray(results[0])

        unique_filters = np.unique(filters)
        bandflux = np.zeros_like(times)
        for flt in unique_filters:
            idx_mask = filters == flt
            amplified_flux = magnifications[idx_mask] * params.get(f"source_flux_{flt}", 0.0)
            bandflux[idx_mask] = amplified_flux

        return bandflux