"""
Image processing utilities for crack detection using MAD thresholding.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, cast
from collections.abc import Iterator

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.morphology import skeletonize

from .logger import get_logger

logger = get_logger('crack_threshold.processor')

ImageBGR = NDArray[np.uint8]
ImageGray = NDArray[np.float32]
MaskImage = NDArray[np.uint8]
TileCoords = tuple[int, int, int, int]
ThresholdResult = tuple[float, float, float]
ColorBGR = tuple[int, int, int]


def to_gray(image_bgr: ImageBGR) -> ImageGray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def tile_indices(h: int, w: int, tile_size: int = 224) -> Iterator[TileCoords]:
    """Generate (y0, y1, x0, x1) for tiles covering the image."""
    for y0 in range(0, h, tile_size):
        y1 = min(y0 + tile_size, h)
        for x0 in range(0, w, tile_size):
            x1 = min(x0 + tile_size, w)
            yield y0, y1, x0, x1


def mad_threshold_tile(tile: ImageGray, k: float) -> ThresholdResult:
    """MAD-based threshold for one tile: T = median - k * MAD."""
    vals = tile.ravel()
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    threshold = med - k * mad
    return threshold, med, mad


def mad_segment(
    gray: ImageGray, 
    k: float = 2.5, 
    tile_size: int = 224
) -> tuple[MaskImage, NDArray[np.float32]]:
    """Apply MAD thresholding tile-by-tile."""
    h, w = map(int, gray.shape)
    crack_mask = np.zeros((h, w), dtype=np.uint8)
    t_map = np.zeros((h, w), dtype=np.float32)

    for y0, y1, x0, x1 in tile_indices(h, w, tile_size):
        tile = gray[y0:y1, x0:x1]
        threshold, _, _ = mad_threshold_tile(tile, k)
        
        tile_mask = (tile < threshold).astype(np.uint8)
        tile_mask *= 255
        
        crack_mask[y0:y1, x0:x1] = tile_mask
        t_map[y0:y1, x0:x1] = threshold

    return crack_mask, t_map


def clean_mask(mask: MaskImage) -> MaskImage:
    """Morphological clean-up."""
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    return closed.astype(np.uint8)


def laplacian_edges(
    gray: ImageGray, 
    crack_mask: MaskImage
) -> tuple[MaskImage, MaskImage]:
    """Laplacian magnitude, restricted to crack region, then threshold."""
    lap = cv2.Laplacian(gray, ddepth=cv2.CV_32F, ksize=3)
    _ = np.abs(lap, out=lap)
    _ = cv2.normalize(lap, lap, 0, 255, cv2.NORM_MINMAX)
    mag_norm = cast(MaskImage, lap.astype(np.uint8))
    
    edges = cv2.bitwise_and(mag_norm, mag_norm, mask=crack_mask)
    _, edges_bin = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return edges_bin.astype(np.uint8), mag_norm


def skeleton_from_mask(mask: MaskImage) -> MaskImage:
    """1-pixel centreline from crack mask."""
    bool_img = mask > 0
    skel = skeletonize(bool_img)
    return cast(MaskImage, skel.astype(np.uint8) * 255)


def overlay_mask(
    image_bgr: ImageBGR, 
    mask: MaskImage, 
    color: ColorBGR = (0, 0, 255), 
    alpha: float = 0.7
) -> ImageBGR:
    """Overlay mask in chosen BGR color over image with transparency alpha."""
    overlay = image_bgr.copy()
    
    if np.any(mask):
        color_layer = np.zeros_like(image_bgr)
        color_layer[mask > 0] = color
        _ = cv2.addWeighted(color_layer, alpha, overlay, 1 - alpha, 0, overlay)
        
    return overlay


class CrackProcessor:
    """Processes images for crack detection using MAD thresholding."""
    
    OUTPUT_TYPES: ClassVar[dict[str, tuple[str, str]]] = {
        'mask': ('Crack Mask', '_mad_mask.png'),
        'skeleton': ('Skeleton', '_mad_skeleton.png'),
        'edges': ('Edge Detection', '_mad_edges.png'),
        'overlay_crack': ('Overlay (Crack)', '_overlay_crack.png'),
        'overlay_skeleton': ('Overlay (Skeleton)', '_overlay_skeleton.png'),
        'overlay_edges': ('Overlay (Edges)', '_overlay_edges.png'),
        'laplacian': ('Laplacian', '_laplacian.png'),
    }
    
    def __init__(self) -> None:
        self.original: ImageBGR | None = None
        self.gray: ImageGray | None = None
        self.crack_mask: MaskImage | None = None
        self.skeleton: MaskImage | None = None
        self.edges: MaskImage | None = None
        self.overlay_crack: ImageBGR | None = None
        self.overlay_skeleton: ImageBGR | None = None
        self.overlay_edges: ImageBGR | None = None
        self.lap_vis: MaskImage | None = None
        self.file_path: Path | None = None
        
        logger.debug("CrackProcessor instance created")
        
    def load_image(self, path: str | Path) -> ImageBGR:
        self.file_path = Path(path)
        logger.info(f"Loading image: {self.file_path}")
        
        self.original = cast(ImageBGR, cv2.imread(str(self.file_path), cv2.IMREAD_COLOR))
        self.gray = to_gray(self.original)
        h, w = map(int, self.original.shape[:2])
        logger.debug(f"Image loaded successfully: {w}x{h} pixels")
        
        return self.original
    
    def process(self, k: float = 2.5, tile_size: int = 224) -> dict[str, NDArray[Any] | None] | None:
        if self.gray is None or self.original is None:
            logger.error("Attempted to process without loaded image")
            raise ValueError("No image loaded. Call load_image first.")
        
        logger.info(f"Processing image with k={k}, tile_size={tile_size}")
        
        crack_mask_raw, _ = mad_segment(self.gray, k=k, tile_size=tile_size)
        self.crack_mask = clean_mask(crack_mask_raw)
        
        edges_bin, lap_vis = laplacian_edges(self.gray, self.crack_mask)
        self.edges = edges_bin
        self.lap_vis = lap_vis
        
        self.skeleton = skeleton_from_mask(self.crack_mask)
        
        self.overlay_crack = overlay_mask(
            self.original, self.crack_mask, color=(0, 0, 255), alpha=0.6
        )
        self.overlay_skeleton = overlay_mask(
            self.original, self.skeleton, color=(0, 255, 255), alpha=0.9
        )
        self.overlay_edges = overlay_mask(
            self.original, self.edges, color=(0, 255, 0), alpha=0.7
        )
        
        logger.info("Processing complete")
        return self.get_outputs()
    
    def get_output(self, output_type: str) -> NDArray[Any] | None:
        output_map: dict[str, NDArray[Any] | None]  = {
            'original': self.original,
            'mask': self.crack_mask,
            'skeleton': self.skeleton,
            'edges': self.edges,
            'overlay_crack': self.overlay_crack,
            'overlay_skeleton': self.overlay_skeleton,
            'overlay_edges': self.overlay_edges,
            'laplacian': self.lap_vis
        }
        return output_map.get(output_type)
    
    def get_outputs(self) -> dict[str, NDArray[Any] | None]:
        return {
            'mask': self.crack_mask,
            'skeleton': self.skeleton,
            'edges': self.edges,
            'overlay_crack': self.overlay_crack,
            'overlay_skeleton': self.overlay_skeleton,
            'overlay_edges': self.overlay_edges,
            'laplacian': self.lap_vis
        }
    
    def is_processed(self) -> bool:
        return self.crack_mask is not None
    
    def save_outputs(
        self, 
        out_dir: str | Path,
        base_name: str, 
        outputs_to_save: list[str] | None = None
    ) -> list[Path]:
        target_dir = Path(out_dir)
        logger.info(f"Saving outputs to: {target_dir}")
        target_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files: list[Path] = []
        
        if outputs_to_save is None:
            outputs_to_save = list(self.OUTPUT_TYPES.keys())
        
        for output_name in outputs_to_save:
            if output_name in self.OUTPUT_TYPES:
                _, suffix = self.OUTPUT_TYPES[output_name]
                img = self.get_output(output_name)
                if img is not None:
                    file_path = target_dir / f"{base_name}{suffix}"
                    cv2.imwrite(str(file_path), img)
                    saved_files.append(file_path)
                    logger.debug(f"Saved: {file_path}")
        
        logger.info(f"Saved {len(saved_files)} files")
        return saved_files
