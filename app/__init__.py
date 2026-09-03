"""Package init -- runs before ANY submodule of `app` is imported, which is
why the OpenMP env vars live here rather than in app/config.py: on macOS,
torch, faiss, and onnxruntime each bundle their own OpenMP runtime, and
loading more than one in the same process crashes (reproduced: `Fatal
Python error: Aborted` inside faiss's search, then `Segmentation fault`
inside torch's load_state_dict, once detection + matching + liveness all
ran in one process). Setting them here means they're in effect no matter
which submodule (`app.config`, `app.detection`, ...) happens to be
imported first, instead of depending on `app.config` specifically being
imported before the others -- see also tests/conftest.py and the
Dockerfile, which set the same vars for entrypoints that don't import
`app` at all (e.g. a bare `pytest` invocation before conftest runs).
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
