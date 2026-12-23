"""Custom exceptions for the defense-tech investment pipeline."""


class PipelineError(Exception):
    """Base class for pipeline failures."""


class MissingDataError(PipelineError):
    """Raised when a required data file is absent or has no usable records."""

    def __init__(self, issues: list[str]) -> None:
        if not issues:
            issues = ["Nieznany brak danych."]
        self.issues = issues
        message = "Brak wymaganych danych:\n" + "\n".join(f"  - {item}" for item in issues)
        super().__init__(message)


class DataAcquisitionError(PipelineError):
    """Raised when one or more automatic acquisition sources failed validation or download."""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        self.exit_code = exit_code
        super().__init__(message)
