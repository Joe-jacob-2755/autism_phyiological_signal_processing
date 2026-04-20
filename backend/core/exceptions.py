"""Custom exception hierarchy for the pipeline."""


class PipelineError(Exception):
    """Base class for pipeline-specific errors."""


class SignalValidationError(PipelineError):
    """Raised when a signal fails physiological plausibility checks."""


class ConfigurationError(PipelineError):
    """Raised when a module config is invalid."""


class AcquisitionError(PipelineError):
    """Raised when data acquisition (M1) fails."""


class GenerationError(PipelineError):
    """Raised when signal generation (M2) fails."""
