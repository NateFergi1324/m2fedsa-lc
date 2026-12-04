"""M2FedSA-LC: learned semantic compression for multimodal federated split learning.

An extension of M2FedSA (Zhang et al., ICML 2024) that inserts a learned
compression module at the uplink cut layer of the U-shaped split architecture.
"""

from .config import Config, FederatedConfig

__version__ = "0.1.0"

__all__ = ["Config", "FederatedConfig", "__version__"]
