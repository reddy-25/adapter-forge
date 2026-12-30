"""Error types. Callers catch these instead of library-specific exceptions."""


class ForgeError(Exception):
    """Base class for all Adapter Forge errors."""


class ConfigError(ForgeError):
    """A run config or setting is invalid."""


class UnsupportedQuantizationError(ForgeError):
    """The requested quantization cannot run on the selected device."""


class DeviceUnavailableError(ForgeError):
    """An explicitly requested device is not available on this machine."""


class DatasetError(ForgeError):
    """A dataset is missing, malformed or does not match its declared version."""


class TrackingError(ForgeError):
    """Experiment tracking or model registry failed."""


class UpstreamError(ForgeError):
    """The inference backend returned an error or could not be reached."""


class UnknownAdapterError(ForgeError):
    """A request named an adapter that is not registered."""
