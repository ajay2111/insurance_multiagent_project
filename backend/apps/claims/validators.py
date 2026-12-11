from pathlib import Path

from django.conf import settings
from rest_framework.exceptions import ValidationError

# File signatures ("magic bytes") for the file types we accept. Metadata such as
# Content-Type or the file name supplied by the client is never trusted.
_FILE_SIGNATURES = (
    ("pdf", "application/pdf", b"%PDF-"),
    ("jpg", "image/jpeg", b"\xff\xd8\xff"),
    ("png", "image/png", b"\x89PNG\r\n\x1a\n"),
)

_EXTENSION_ALIASES = {"jpeg": "jpg"}


class ValidatedDocument:
    __slots__ = ("original_name", "extension", "mime_type", "size")

    def __init__(self, *, original_name, extension, mime_type, size):
        self.original_name = original_name
        self.extension = extension
        self.mime_type = mime_type
        self.size = size


def _detect_file_type(head):
    for extension, mime_type, signature in _FILE_SIGNATURES:
        if head.startswith(signature):
            return extension, mime_type
    return None, None


def validate_claim_document(uploaded_file):
    """
    Validate an uploaded claim document and return server-derived metadata.

    Checks, in order:
    * extension is in ``CLAIM_DOCUMENT_ALLOWED_EXTENSIONS``
    * file size is within ``CLAIM_DOCUMENT_MAX_SIZE``
    * the file content actually matches an allowed type (magic bytes)
    * the real content type matches the supplied extension
    """
    allowed_extensions = {
        extension.lower()
        for extension in getattr(
            settings, "CLAIM_DOCUMENT_ALLOWED_EXTENSIONS", ["pdf", "jpg", "jpeg", "png"]
        )
    }
    max_size = getattr(settings, "CLAIM_DOCUMENT_MAX_SIZE", 10 * 1024 * 1024)

    original_name = Path(uploaded_file.name or "").name[:255]
    extension = Path(original_name).suffix.lower().lstrip(".")

    if extension not in allowed_extensions:
        raise ValidationError(
            {"file": f"Unsupported file extension. Allowed: {sorted(allowed_extensions)}."}
        )

    if uploaded_file.size > max_size:
        raise ValidationError(
            {"file": f"File is too large. Maximum size is {max_size // (1024 * 1024)} MB."}
        )

    head = uploaded_file.read(16)
    uploaded_file.seek(0)

    detected_extension, mime_type = _detect_file_type(head)
    if detected_extension is None:
        raise ValidationError({"file": "Unsupported or unrecognised file content."})

    supplied_extension = _EXTENSION_ALIASES.get(extension, extension)
    if supplied_extension != detected_extension:
        raise ValidationError(
            {"file": "File content does not match its extension."}
        )

    return ValidatedDocument(
        original_name=original_name,
        extension=detected_extension,
        mime_type=mime_type,
        size=uploaded_file.size,
    )
