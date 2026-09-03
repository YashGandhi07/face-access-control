"""Must run before torch/faiss/onnxruntime are imported by any test module.

On macOS, torch, faiss, and onnxruntime each bundle their own OpenMP
runtime; loading more than one in the same process aborts or segfaults
once actual inference happens (reproduced: `Fatal Python error: Aborted`
inside faiss's search, then `Segmentation fault` inside torch's
load_state_dict, once tests exercising all three libraries ran in the same
session). KMP_DUPLICATE_LIB_OK=TRUE lets multiple copies coexist;
OMP_NUM_THREADS=1 avoids the thread-pool contention between them that
still crashes even with duplicates allowed. Harmless on Linux (CI), where
this conflict doesn't occur.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
