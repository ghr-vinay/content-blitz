from base64 import b64decode
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from openai import OpenAI
from openai.types import ImagesResponse
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from src.integrations.base_tool import BaseImageTool
from src.utils.logger import get_logger

logger = get_logger(__name__)

ImageSize = Literal["1024x1024", "1792x1024", "1024x1792"]
ImageQuality = Literal["low", "medium", "high", "auto"]


class DallE3Client(BaseImageTool):
    """Generate images with GPT Image and save them as local PNG files."""

    def __init__(
        self,
        api_key: str,
        size: ImageSize = "1024x1024",
        quality: ImageQuality = "auto",
    ) -> None:
        self._client = OpenAI(api_key=api_key)
        self._size = size
        self._quality = quality
        logger.info(
            "GPT Image client initialised | size=%s | quality=%s", size, quality
        )

    def generate_image(self, prompt: str, **kwargs: Any) -> str:
        """Return a temporary PNG path, with optional size and quality overrides."""
        size: ImageSize = kwargs.get("size", self._size)
        quality: ImageQuality = kwargs.get("quality", self._quality)

        logger.debug(
            "GPT Image request | size=%s | quality=%s | prompt_len=%d",
            size, quality, len(prompt),
        )

        response = self._request_image(prompt, size, quality)
        encoded_image = response.data[0].b64_json if response.data else None
        if not encoded_image:
            raise RuntimeError("Image API returned no image data")

        image_bytes = b64decode(encoded_image, validate=True)
        # The Image API defaults to PNG.
        image_file = NamedTemporaryFile(prefix="contentblitz-", suffix=".png", delete=False)
        image_path = Path(image_file.name)
        try:
            with image_file:
                image_file.write(image_bytes)
        except OSError:
            image_path.unlink(missing_ok=True)
            raise

        logger.info("GPT Image generated | path=%s", image_path)
        return str(image_path)

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _request_image(self, prompt: str, size: ImageSize, quality: ImageQuality) -> ImagesResponse:
        return self._client.images.generate(
            model="gpt-image-2.6-flare",
            prompt=prompt,
            size=size,
            quality=quality,
            n=1,
        )
