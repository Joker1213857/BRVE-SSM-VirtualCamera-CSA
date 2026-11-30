import numpy as np
np.int = int
np.float = float
np.bool = bool
import mmcv

from .version import __version__, version_info

__all__ = ['__version__', 'version_info']
