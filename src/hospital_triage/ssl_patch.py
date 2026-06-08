"""
SSL configuration for corporate proxy environments.

Uses `truststore` to inject the OS native certificate store (which already
contains the corporate root CA) into Python's ssl module.
This is the proper fix — it keeps SSL verification enabled but trusts the
system's certificates instead of only certifi's bundle.
"""
import os
import ssl
import warnings

# Use cached HuggingFace models — avoids slow network checks on corporate proxies
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def patch_ssl() -> None:
    """Inject system certificate store into Python ssl."""
    try:
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        # truststore not available — fall back to disabling verification
        # (not recommended for production, but keeps the system functional)
        ssl._create_default_https_context = ssl._create_unverified_context
        warnings.warn(
            "truststore not installed; SSL verification disabled. "
            "Run: uv add truststore",
            stacklevel=2,
        )
    except Exception as exc:
        # On some systems (non-Windows) truststore may fail; fall back gracefully
        ssl._create_default_https_context = ssl._create_unverified_context
        warnings.warn(
            f"truststore injection failed ({exc}); falling back to no-verify.",
            stacklevel=2,
        )


# Apply automatically on import
patch_ssl()
