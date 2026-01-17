import os
import pickle
import hashlib
import json
from functools import wraps
from pathlib import Path

# Provide a default cache directory
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def generate_cache_key(func_name, *args, **kwargs):
    """
    Generate a deterministic hash based on function name and arguments.
    """
    def serialize(obj):
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if hasattr(obj, "__dict__"):
            return str(obj.__dict__)
        return str(obj)

    key_str = f"{func_name}:"
    key_str += json.dumps([serialize(a) for a in args], sort_keys=True)
    key_str += json.dumps({k: serialize(v) for k, v in kwargs.items()}, sort_keys=True)
    
    return hashlib.md5(key_str.encode("utf-8")).hexdigest()

def smart_cache(filename_prefix=None):
    """
    Decorator to cache function results to disk.
    If 'filename_prefix' is provided, it is used as part of the filename.
    Otherwise, the function name is used.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Resolve prefix
            prefix = filename_prefix or func.__name__
            
            # Generate unique hash key
            key = generate_cache_key(func.__name__, *args, **kwargs)
            
            cache_file = CACHE_DIR / f"{prefix}_{key}.pkl"
            
            if cache_file.exists():
                print(f"✅ [CACHE] Loading result for {prefix} from {cache_file}")
                with open(cache_file, "rb") as f:
                    return pickle.load(f)
            
            print(f"⚙️ [COMPUTE] Running {prefix} (Key: {key})...")
            result = func(*args, **kwargs)
            
            with open(cache_file, "wb") as f:
                pickle.dump(result, f)
            print(f"💾 [CACHE] Saved {prefix} to {cache_file}")
            
            return result
        return wrapper
    return decorator
