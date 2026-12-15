""" Pluggable Large Quantitative Model (LQM) architecture registry for llamojo."""

from std.collections import List


struct LQMArchitectureInfo(Copyable, Movable):
    """ Metadata describing a supported LQM / time-series architecture."""

    var name: String
    var description: String
    var supports_covariates: Bool
    var supports_quantiles: Bool
    var supports_imputation: Bool

    def __init__( out self,
            name: String,
            description: String,
            supports_covariates: Bool = True,
            supports_quantiles: Bool = True,
            supports_imputation: Bool = True,
        ):
        """ Initialize an `LQMArchitectureInfo` descriptor."""
        self.name = name
        self.description = description
        self.supports_covariates = supports_covariates
        self.supports_quantiles = supports_quantiles
        self.supports_imputation = supports_imputation


def list_lqm_architectures() -> List[LQMArchitectureInfo]:
    """ Return the list of LQM architectures natively supported by llamojo."""
    var archs = List[LQMArchitectureInfo]()
    archs.append(
        LQMArchitectureInfo(
            name="timestral",
            description="Mistral Timestral dual-axis time-series foundation model",
            supports_covariates=True,
            supports_quantiles=True,
            supports_imputation=True,
        )
    )
    archs.append(
        LQMArchitectureInfo(
            name="timesfm",
            description="Google TimesFM 2.5 decoder-only time-series foundation model",
            supports_covariates=False,
            supports_quantiles=True,
            supports_imputation=True,
        )
    )
    return archs^


def is_lqm_architecture(arch: String) -> Bool:
    """ Return True if `arch` is a registered LQM architecture name."""
    var archs = list_lqm_architectures()
    for i in range(len(archs)):
        if archs[i].name == arch:
            return True
    return False
