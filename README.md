# Crack Threshold

A professional tool for detecting cracks in images using MAD (Median Absolute Deviation) thresholding.

## Features

- **MAD Thresholding**: Robust crack segmentation suitable for variable lighting conditions.
- **Comparing View**: Split-pane interface to compare original images with processed results (Mask, Skeleton, Overlay).
- **Batch Processing**: Process multiple images efficiently.
- **Flexible Export**: Save results as individual files, folders, or ZIP archives with customizable output types (Masks, Skeletons, Overlays).
- **Modern UI**: Dark-themed PyQt5 interface for comfortable usage.

## Installation

Requires Python 3.11+.

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd crack-threshold
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   # or with uv
   uv sync
   ```

## Usage

Run the application:

```bash
python main.py
```

### Workflow

1. **Select Images**: Drag and drop images or use the "Select Images" button.
2. **Adjust Parameters**:
   - `k`: Sensitivity of the threshold (lower = more sensitive).
   - `tile_size`: Size of the local processing window.
3. **Process**: Click "Process" to generate results.
4. **Inspect**: use the preview pane or the "Compare" toggle to inspect detections.
5. **Export**: Select desired outputs (Mask, Skeleton, Overlays) and export to your preferred location.

## Project Structure

```
src/
├── app.py                 # Main GUI Application
├── styles/                # UI Stylesheets
└── utils/
    ├── image_processor.py # Core algorithm (MAD, Skeletonization)
    └── logger.py          # Logging configuration
```

## Logs

Logs are stored in `src/logs/` for troubleshooting processing issues.
