"""SIR_RNN backend package."""

from sir_rnn.config import AppConfig, get_config, get_device_info, set_global_seed

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AppConfig",
    "get_config",
    "get_device_info",
    "set_global_seed",
]
