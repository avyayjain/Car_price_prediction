"""CarDekho Used-Car Price Intelligence package."""

from cardekho.config import AppConfig, load_config
from cardekho.logging_config import get_logger, setup_logging

__all__ = [
    "AppConfig",
    "__version__",
    "get_logger",
    "load_config",
    "setup_logging",
]

__version__ = "0.1.0"
