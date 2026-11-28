"""Process-wide runtime guards shared by the local ML models."""

from __future__ import annotations

import threading

# FastAPI runs sync endpoints in a thread pool (up to 40 threads). Letting every
# thread run torch inference at once multiplies activation buffers and malloc
# arenas, which is what pushed the API container into OOM. One model call at a
# time keeps peak memory flat; each call is only tens of milliseconds on CPU.
MODEL_LOCK = threading.Lock()
