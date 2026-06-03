# Runtime hook for VMM-FRC
# This hook runs before the main application starts

import os
import sys

# Suppress Qt plugin warnings
os.environ['QT_LOGGING_RULES'] = '*.debug=false;qt.qpa.*=false'

# Set VTK environment for PyVista
os.environ['VTK_SMP_BACKEND_IN_USE'] = 'Sequential'

# Optional GPU support: if gpu_packages/ exists next to the executable,
# add it to sys.path so CuPy can be imported from there.
# Users install GPU support by running enable_gpu.bat (bundled in the app directory).
_gpu_packages = os.path.join(os.path.dirname(sys.executable), 'gpu_packages')
if os.path.isdir(_gpu_packages):
    sys.path.insert(0, _gpu_packages)
