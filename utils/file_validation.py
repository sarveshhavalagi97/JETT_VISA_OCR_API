"""
File validation and sanitization utilities for PCI compliance.
Validates magic bytes, MIME types, and sanitizes images by re-encoding.
"""

import io
from typing import Optional, Tuple

try:
    import magic
except ImportError:
    magic = None

try:
    from PIL import Image, ImageOps
except ImportError:
    Image = None
    ImageOps = None

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

from utils.log import logger

# Magic bytes (file signatures) for validation
MAGIC_BYTES = {
    "jpeg": [b"\xff\xd8\xff"],
    "jpg": [b"\xff\xd8\xff"],
    "png": [b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a"],
    "pdf": [b"%PDF"],
}

# Maximum image dimensions (prevent resource exhaustion)
MAX_IMAGE_WIDTH = 10000
MAX_IMAGE_HEIGHT = 10000


def verify_magic_bytes(file_content: bytes, extension: str) -> bool:
    """
    Verify file magic bytes match the expected signature for the extension.
    
    Args:
        file_content: File content as bytes
        extension: File extension (lowercase, without dot)
    
    Returns:
        True if magic bytes match, False otherwise
    """
    if not file_content:
        return False
    
    expected_signatures = MAGIC_BYTES.get(extension.lower())
    if not expected_signatures:
        logger.warning("No magic bytes defined for extension: %s", extension)
        return False
    
    for signature in expected_signatures:
        if file_content.startswith(signature):
            return True
    
    logger.error(
        "Magic bytes mismatch for extension '%s'. Expected one of %s, got %s",
        extension,
        [sig.hex() for sig in expected_signatures],
        file_content[:min(16, len(file_content))].hex(),
    )
    return False


def detect_mime_type(file_content: bytes) -> Optional[str]:
    """
    Detect actual MIME type from file content using python-magic.
    
    Args:
        file_content: File content as bytes
    
    Returns:
        MIME type string or None if detection fails
    """
    if magic is None:
        logger.warning("python-magic not available, skipping content-based MIME detection")
        return None
    
    try:
        mime = magic.from_buffer(file_content, mime=True)
        return mime.lower() if mime else None
    except Exception as exc:
        logger.warning("MIME type detection failed: %s", exc)
        return None


def validate_and_sanitize_image(
    file_content: bytes, extension: str, max_width: int = MAX_IMAGE_WIDTH, max_height: int = MAX_IMAGE_HEIGHT
) -> Tuple[bytes, str]:
    """
    Validate image using Pillow, check dimensions, and re-encode to strip metadata.
    
    Args:
        file_content: Original image bytes
        extension: File extension (jpg, png, etc.)
        max_width: Maximum allowed image width
        max_height: Maximum allowed image height
    
    Returns:
        Tuple of (sanitized_image_bytes, output_format)
    
    Raises:
        ValueError: If image is invalid, corrupted, or exceeds size limits
    """
    if Image is None:
        logger.warning("Pillow not available, skipping image validation and sanitization")
        return file_content, extension
    
    try:
        # Open and validate image
        image = Image.open(io.BytesIO(file_content))
        
        # Verify image is not corrupted
        image.verify()
        
        # Re-open after verify (verify() closes the image)
        image = Image.open(io.BytesIO(file_content))
        
        # Check dimensions
        width, height = image.size
        if width > max_width or height > max_height:
            raise ValueError(
                f"Image dimensions ({width}x{height}) exceed maximum allowed ({max_width}x{max_height})"
            )
        
        # Auto-orient image (strip EXIF orientation)
        image = ImageOps.exif_transpose(image)
        
        # Determine output format
        if extension.lower() in ("jpg", "jpeg"):
            output_format = "JPEG"
            # Convert RGBA to RGB for JPEG
            if image.mode in ("RGBA", "LA", "P"):
                background = Image.new("RGB", image.size, (255, 255, 255))
                if image.mode == "P":
                    image = image.convert("RGBA")
                background.paste(image, mask=image.split()[-1] if image.mode == "RGBA" else None)
                image = background
            elif image.mode != "RGB":
                image = image.convert("RGB")
        elif extension.lower() == "png":
            output_format = "PNG"
            if image.mode not in ("RGB", "RGBA", "L"):
                image = image.convert("RGBA")
        else:
            # For other formats, keep original but validate
            output_format = image.format or "JPEG"
            if image.mode not in ("RGB", "RGBA", "L"):
                image = image.convert("RGB")
        
        # Re-encode to strip metadata and hidden payloads
        output = io.BytesIO()
        image.save(output, format=output_format, quality=95, optimize=True)
        sanitized_bytes = output.getvalue()
        
        logger.info(
            "Image sanitized: %sx%s, mode=%s, original_size=%s, sanitized_size=%s",
            width,
            height,
            image.mode,
            len(file_content),
            len(sanitized_bytes),
        )
        
        return sanitized_bytes, output_format.lower()
        
    except Exception as exc:
        logger.error("Image validation/sanitization failed: %s", exc)
        raise ValueError(f"Invalid or corrupted image: {str(exc)}") from exc


def validate_file_content(
    file_content: bytes, extension: str, expected_mime: Optional[str] = None
) -> Tuple[bool, Optional[str]]:
    """
    Comprehensive file content validation: magic bytes and MIME type detection.
    
    Args:
        file_content: File content as bytes
        extension: File extension (lowercase, without dot)
        expected_mime: Expected MIME type (optional, for validation)
    
    Returns:
        Tuple of (is_valid, detected_mime_type)
    """
    # Verify magic bytes
    if not verify_magic_bytes(file_content, extension):
        return False, None
    
    # Detect actual MIME type from content
    detected_mime = detect_mime_type(file_content)
    
    # If we have expected MIME and detection worked, validate match
    if expected_mime and detected_mime:
        expected_base = expected_mime.split("/")[-1].lower()
        detected_base = detected_mime.split("/")[-1].lower()
        
        # Allow some flexibility (e.g., jpeg vs jpg)
        mime_map = {
            "jpeg": ["jpeg", "jpg"],
            "jpg": ["jpeg", "jpg"],
            "png": ["png"],
            "pdf": ["pdf"],
        }
        
        allowed_types = mime_map.get(extension.lower(), [extension.lower()])
        if detected_base not in allowed_types:
            logger.error(
                "MIME type mismatch: expected %s (extension %s), detected %s",
                expected_mime,
                extension,
                detected_mime,
            )
            return False, detected_mime
    
    return True, detected_mime


def validate_pdf(file_content: bytes) -> None:
    """
    Validate PDF by opening it with PyMuPDF to ensure it's valid and not corrupted.
    
    Args:
        file_content: PDF content as bytes
    
    Raises:
        ValueError: If PDF is invalid, corrupted, or cannot be opened
    """
    if fitz is None:
        logger.warning("PyMuPDF not available, skipping PDF validation")
        return
    
    try:
        # Open PDF from bytes to validate it's a real, valid PDF
        doc = fitz.open(stream=file_content, filetype="pdf")
        
        # Check if PDF has at least one page
        if len(doc) == 0:
            doc.close()
            raise ValueError("PDF has no pages")
        
        # Try to access first page to ensure it's not corrupted
        try:
            page = doc.load_page(0)
            # Just accessing the page validates it
            _ = page.rect  # Access page properties to trigger validation
        except Exception as page_exc:
            doc.close()
            raise ValueError(f"PDF first page is corrupted: {page_exc}") from page_exc
        
        doc.close()
        
    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Invalid or corrupted PDF: {str(exc)}") from exc

