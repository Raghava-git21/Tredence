from functools import lru_cache
import time
from typing import Any

# Simple In-Memory Caching (LRU)
@lru_cache(maxsize=128)
def get_cached_config(config_key: str) -> str:
    """
    Optimizes repeated requests using in-memory caching.
    """
    # Simulate expensive lookup
    time.sleep(0.5)
    return f"ConfigValue_for_{config_key}"

class SimpleCache:
    """
    Extensible cache class (could be linked to Redis).
    """
    def __init__(self):
        self._cache = {}

    def get(self, key: str) -> Any:
        return self._cache.get(key)

    def set(self, key: str, value: Any):
        self._cache[key] = value

global_cache = SimpleCache()
