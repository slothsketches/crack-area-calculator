"""
Crack Threshold Application
A premium PySide6 GUI for crack detection using MAD thresholding.
"""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional, final

# Set Qt API to PySide6 for qtawesome and others
os.environ["QT_API"] = "pyside6"

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QSize, QThread, Signal, QUrl, QMimeData, Slot
from PySide6.QtGui import QImage, QPixmap, QFont, QDragEnterEvent, QDropEvent, QResizeEvent, QAction
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QFileDialog, QListWidget, QListWidgetItem,
    QGroupBox, QRadioButton, QButtonGroup, QProgressBar,
    QComboBox, QSplitter, QFrame, QMessageBox, QScrollArea, QSizePolicy,
    QCheckBox, QAbstractButton
)
import qtawesome as qta
from typing_extensions import override


from .utils.image_processor import CrackProcessor
from .utils.logger import get_logger


# Module logger
logger = get_logger('crack_threshold.app')


def load_stylesheet() -> str:
    style_path = Path(__file__).parent / 'styles' / 'dark_theme.qss'
    if style_path.exists():
        with open(style_path, 'r') as f:
            return f.read()
    return ""

@final
class ProcessingThread(QThread):
    """Background thread for image processing."""
    
    progress = Signal(int, str)
    finished = Signal(dict)
    error = Signal(str)
    
    def __init__(self, file_path: str, k_value: float, tile_size: int) -> None:
        super().__init__()
        self.file_path = file_path
        self.k_value = k_value
        self.tile_size = tile_size
        logger.debug(f"ProcessingThread created for: {file_path}")
        
    @override
    def run(self) -> None:
        try:
            logger.info(f"Processing started: {Path(self.file_path).name}")
            self.progress.emit(10, "Loading image...")
            
            processor = CrackProcessor()
            processor.load_image(self.file_path)
            
            self.progress.emit(30, "Processing...")
            results = processor.process(k=self.k_value, tile_size=self.tile_size)
            
            self.progress.emit(100, "Complete")
            logger.info(f"Processing complete: {Path(self.file_path).name}")
            
            self.finished.emit({
                'path': self.file_path,
                'processor': processor,
                'results': results
            })
        except Exception as exc:
            logger.exception(f"Processing failed for {self.file_path}: {exc}")
            self.error.emit(str(exc))


@final
class BatchExportThread(QThread):
    """Background thread for batch export."""
    
    progress = Signal(int, str)
    finished = Signal(list)
    error = Signal(str)
    
    def __init__(
        self, 
        processors: list[tuple[str, CrackProcessor]], 
        output_dir: str, 
        output_types: Optional[list[str]], 
        zip_path: Optional[str] = None
    ) -> None:
        super().__init__()
        self.processors = processors
        self.output_dir = output_dir
        self.output_types = output_types
        self.zip_path = zip_path
        logger.debug(f"BatchExportThread created for {len(processors)} files")
        
    @override
    def run(self) -> None:
        try:
            logger.info(f"Export started: {len(self.processors)} files")
            saved_files: list[Path] = []
            total = len(self.processors)
            
            if self.zip_path:
                export_dir = Path(tempfile.mkdtemp())
                logger.debug(f"Using temp directory for ZIP: {export_dir}")
            else:
                export_dir = Path(self.output_dir)
            
            for i, (path, processor) in enumerate(self.processors):
                base_name = Path(path).stem
                self.progress.emit(int((i / total) * 80), f"Exporting {base_name}...")
                
                files = processor.save_outputs(export_dir, base_name, self.output_types)
                saved_files.extend(files)
                logger.debug(f"Exported {len(files)} files for {base_name}")
            
            if self.zip_path:
                self.progress.emit(85, "Creating ZIP archive...")
                logger.info(f"Creating ZIP archive: {self.zip_path}")
                
                with zipfile.ZipFile(self.zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
                    for f in saved_files:
                        zf.write(f, f.name)
                saved_files = [Path(self.zip_path)]
                
                # Cleanup temp files
                for f in export_dir.iterdir():
                    f.unlink()
                export_dir.rmdir()
                logger.debug("Cleaned up temp directory")
            
            self.progress.emit(100, "Export complete")
            logger.info(f"Export complete: {len(saved_files)} files saved")
            # Convert Paths to strings for signal compatibility if needed, but Path is usually fine
            self.finished.emit([str(f) for f in saved_files])
            
        except Exception as exc:
            logger.exception(f"Export failed: {exc}")
            self.error.emit(str(exc))


class PreviewWidget(QFrame):
    """Widget for displaying an image preview with label."""
    
    def __init__(self, title="Preview"):
        super().__init__()
        self.setObjectName("previewFrame")
        self._image = None
        self._title = title
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        
        self.title_label = QLabel(title)
        self.title_label.setObjectName("sectionLabel")
        self.title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.title_label)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setAlignment(Qt.AlignCenter)
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(200, 200)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        scroll.setWidget(self.image_label)
        
        layout.addWidget(scroll, 1)
        
    def set_title(self, title):
        self._title = title
        self.title_label.setText(title)
        
    def set_image(self, img):
        """Set image from numpy array (BGR or grayscale)."""
        self._image = img
        
        if img is None:
            self.image_label.clear()
            self.image_label.setText("No image")
            self.image_label.setStyleSheet("color: #555555;")
            return
            
        self.image_label.setStyleSheet("")
        
        if len(img.shape) == 2:
            h, w = img.shape
            bytes_per_line = w
            q_img = QImage(img.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        else:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w, ch = img_rgb.shape
            bytes_per_line = ch * w
            q_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.image_label.setPixmap(scaled)
        
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._image is not None:
            self.set_image(self._image)


class SplitCompareWidget(QWidget):
    """Widget for side-by-side image comparison."""
    
    def __init__(self):
        super().__init__()
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        
        # Controls row
        controls = QHBoxLayout()
        controls.setSpacing(12)
        
        controls.addWidget(QLabel("Left:"))
        self.left_image_combo = QComboBox()
        self.left_image_combo.setMinimumWidth(150)
        controls.addWidget(self.left_image_combo)
        
        controls.addWidget(QLabel("View:"))
        self.left_view_combo = QComboBox()
        self.left_view_combo.setMinimumWidth(120)
        controls.addWidget(self.left_view_combo)
        
        controls.addSpacing(20)
        
        controls.addWidget(QLabel("Right:"))
        self.right_image_combo = QComboBox()
        self.right_image_combo.setMinimumWidth(150)
        controls.addWidget(self.right_image_combo)
        
        controls.addWidget(QLabel("View:"))
        self.right_view_combo = QComboBox()
        self.right_view_combo.setMinimumWidth(120)
        controls.addWidget(self.right_view_combo)
        
        controls.addStretch()
        layout.addLayout(controls)
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(4)
        
        self.left_preview = PreviewWidget("Left")
        self.right_preview = PreviewWidget("Right")
        
        splitter.addWidget(self.left_preview)
        splitter.addWidget(self.right_preview)
        splitter.setSizes([1, 1])
        
        layout.addWidget(splitter, 1)
        
        # Initialize view options
        self._view_options = ['original', 'mask', 'skeleton', 'edges', 'overlay_crack', 'overlay_skeleton', 'overlay_edges']
        self._view_labels = ['Original', 'Mask', 'Skeleton', 'Edges', 'Overlay (Crack)', 'Overlay (Skeleton)', 'Overlay (Edges)']
        
        for label in self._view_labels:
            self.left_view_combo.addItem(label)
            self.right_view_combo.addItem(label)
            
        # Signals
        self.left_image_combo.currentIndexChanged.connect(self._update_left)
        self.left_view_combo.currentIndexChanged.connect(self._update_left)
        self.right_image_combo.currentIndexChanged.connect(self._update_right)
        self.right_view_combo.currentIndexChanged.connect(self._update_right)
        
        self._processors = {}
        
    def set_processors(self, processors):
        """Set available processors (path -> processor dict)."""
        self._processors = processors
        
        # Update image combos
        self.left_image_combo.blockSignals(True)
        self.right_image_combo.blockSignals(True)
        
        self.left_image_combo.clear()
        self.right_image_combo.clear()
        
        for path in processors.keys():
            name = Path(path).name
            self.left_image_combo.addItem(name, path)
            self.right_image_combo.addItem(name, path)
            
        self.left_image_combo.blockSignals(False)
        self.right_image_combo.blockSignals(False)
        
        self._update_left()
        self._update_right()
        
    def _get_image(self, path, view_type):
        """Get image for path and view type."""
        if path not in self._processors:
            return None
            
        processor = self._processors[path]
        
        if view_type == 'original':
            return processor.original
        else:
            return processor.get_output(view_type)
            
    def _update_left(self):
        """Update left preview."""
        idx = self.left_image_combo.currentIndex()
        if idx < 0:
            self.left_preview.set_image(None)
            return
            
        path = self.left_image_combo.currentData()
        view_idx = self.left_view_combo.currentIndex()
        view_type = self._view_options[view_idx] if view_idx >= 0 else 'original'
        
        img = self._get_image(path, view_type)
        self.left_preview.set_image(img)
        self.left_preview.set_title(f"{Path(path).stem} - {self._view_labels[view_idx]}")
        
    def _update_right(self):
        """Update right preview."""
        idx = self.right_image_combo.currentIndex()
        if idx < 0:
            self.right_preview.set_image(None)
            return
            
        path = self.right_image_combo.currentData()
        view_idx = self.right_view_combo.currentIndex()
        view_type = self._view_options[view_idx] if view_idx >= 0 else 'original'
        
        img = self._get_image(path, view_type)
        self.right_preview.set_image(img)
        self.right_preview.set_title(f"{Path(path).stem} - {self._view_labels[view_idx]}")


# ============================================================
# MAIN WINDOW
# ============================================================
class CrackThresholdApp(QMainWindow):
    """Main application window."""
    
    def __init__(self) -> None:
        super().__init__()
        logger.info("Initializing CrackThresholdApp")
        
        self.setWindowTitle("Crack Threshold Analyzer")
        self.setMinimumSize(1200, 800)
        self.setAcceptDrops(True)
        
        # State
        self.file_paths: list[str] = []
        self.processors: dict[str, CrackProcessor] = {}
        self.current_path: Optional[str] = None
        self.current_view: str = 'original'
        self._compare_mode: bool = False
        self._last_processed_k: Optional[float] = None
        self._last_processed_tile: Optional[int] = None
        
        self._setup_ui()
        self._connect_signals()
        logger.debug("CrackThresholdApp initialized")
        
    def _setup_ui(self):
        """Build the user interface."""
        central = QWidget()
        self.setCentralWidget(central)
        
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(16, 16, 16, 16)
        main_layout.setSpacing(16)
        
        left_panel = self._create_left_panel()
        left_panel.setFixedWidth(340)
        
        right_panel = self._create_right_panel()
        
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)
        
    def _create_left_panel(self):
        """Create the left control panel."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(12)
        
        title = QLabel("Crack Threshold")
        title.setObjectName("titleLabel")
        layout.addWidget(title)
        
        file_group = QGroupBox("Image Selection")
        file_layout = QVBoxLayout(file_group)
        
        self.select_btn = QPushButton(qta.icon('mdi.folder-open', color='#FFFFFF'), " Select Images")
        self.select_btn.setObjectName("primaryButton")
        self.select_btn.setIconSize(QSize(20, 20))
        file_layout.addWidget(self.select_btn)
        
        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(80)
        self.file_list.setMaximumHeight(200)
        file_layout.addWidget(self.file_list)
        
        self.clear_btn = QPushButton(qta.icon('mdi.close-circle', color='#888888'), " Clear All")
        self.clear_btn.setEnabled(False)
        file_layout.addWidget(self.clear_btn)
        
        layout.addWidget(file_group)
        
        controls_group = QGroupBox("Threshold Settings")
        controls_layout = QVBoxLayout(controls_group)
        
        k_label = QLabel("K Value (Sensitivity)")
        k_label.setObjectName("sectionLabel")
        controls_layout.addWidget(k_label)
        
        k_row = QHBoxLayout()
        self.k_slider = QSlider(Qt.Horizontal)
        self.k_slider.setRange(10, 50)
        self.k_slider.setValue(25)
        self.k_label = QLabel("2.5")
        self.k_label.setMinimumWidth(35)
        k_row.addWidget(self.k_slider)
        k_row.addWidget(self.k_label)
        controls_layout.addLayout(k_row)
        
        tile_label = QLabel("Tile Size")
        tile_label.setObjectName("sectionLabel")
        controls_layout.addWidget(tile_label)
        
        tile_row = QHBoxLayout()
        self.tile_slider = QSlider(Qt.Horizontal)
        self.tile_slider.setRange(64, 512)
        self.tile_slider.setValue(224)
        self.tile_slider.setSingleStep(32)
        self.tile_label = QLabel("224")
        self.tile_label.setMinimumWidth(35)
        tile_row.addWidget(self.tile_slider)
        tile_row.addWidget(self.tile_label)
        controls_layout.addLayout(tile_row)
        
        self.process_btn = QPushButton(qta.icon('mdi.play', color='#FFFFFF'), " Process")
        self.process_btn.setObjectName("primaryButton")
        self.process_btn.setEnabled(False)
        controls_layout.addWidget(self.process_btn)
        
        # Preview parameters indicator
        self.preview_params_label = QLabel("")
        self.preview_params_label.setObjectName("subtleLabel")
        self.preview_params_label.setWordWrap(True)
        controls_layout.addWidget(self.preview_params_label)
        
        layout.addWidget(controls_group)
        
        layout.addWidget(controls_group)
        
        output_group = QGroupBox("Output Selection")
        output_layout = QVBoxLayout(output_group)
        
        self.output_checkboxes = {}
        for key, (label, _) in CrackProcessor.OUTPUT_TYPES.items():
            cb = QCheckBox(label)
            cb.setChecked(True)
            self.output_checkboxes[key] = cb
            output_layout.addWidget(cb)
            
        # Select/deselect all
        btn_row = QHBoxLayout()
        self.select_all_btn = QPushButton("Select All")
        self.deselect_all_btn = QPushButton("Deselect All")
        btn_row.addWidget(self.select_all_btn)
        btn_row.addWidget(self.deselect_all_btn)
        output_layout.addLayout(btn_row)
        
        layout.addWidget(output_group)
        
        layout.addWidget(output_group)
        
        export_group = QGroupBox("Export")
        export_layout = QVBoxLayout(export_group)
        
        self.export_mode_widget = QWidget()
        export_mode_layout = QVBoxLayout(self.export_mode_widget)
        export_mode_layout.setContentsMargins(0, 0, 0, 8)
        
        self.export_folder_radio = QRadioButton("Save to folder")
        self.export_zip_radio = QRadioButton("Save as ZIP")
        self.export_folder_radio.setChecked(True)
        
        self.export_group = QButtonGroup()
        self.export_group.addButton(self.export_folder_radio)
        self.export_group.addButton(self.export_zip_radio)
        
        export_mode_layout.addWidget(self.export_folder_radio)
        export_mode_layout.addWidget(self.export_zip_radio)
        
        export_layout.addWidget(self.export_mode_widget)
        self.export_mode_widget.hide()
        
        self.export_btn = QPushButton(qta.icon('mdi.content-save', color='#FFFFFF'), " Save Results")
        self.export_btn.setObjectName("successButton")
        self.export_btn.setEnabled(False)
        export_layout.addWidget(self.export_btn)
        
        layout.addWidget(export_group)
        
        # Progress
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        
        self.status_label = QLabel("")
        self.status_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.status_label)
        
        layout.addStretch()
        
        scroll.setWidget(panel)
        return scroll
        
    def _create_right_panel(self):
        """Create the right preview panel."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        
        # Mode toggle and view buttons
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        
        # View toggle buttons
        self.view_buttons = {}
        views = [
            ('original', 'Original', 'mdi.image'),
            ('mask', 'Mask', 'mdi.texture-box'),
            ('skeleton', 'Skeleton', 'mdi.chart-timeline-variant'),
            ('edges', 'Edges', 'mdi.vector-polyline'),
            ('overlay_crack', 'Overlay', 'mdi.layers'),
        ]
        
        self.view_button_group = QButtonGroup()
        
        for view_id, label, icon in views:
            btn = QPushButton(qta.icon(icon, color='#888888'), f" {label}")
            btn.setCheckable(True)
            btn.setObjectName("viewButton")
            btn.setProperty('view_id', view_id)
            if view_id == 'original':
                btn.setChecked(True)
            self.view_buttons[view_id] = btn
            self.view_button_group.addButton(btn)
            top_row.addWidget(btn)
        
        top_row.addStretch()
        
        # Compare mode toggle
        self.compare_btn = QPushButton(qta.icon('mdi.compare', color='#888888'), " Compare")
        self.compare_btn.setCheckable(True)
        self.compare_btn.setObjectName("viewButton")
        top_row.addWidget(self.compare_btn)
        
        layout.addLayout(top_row)
        
        # Stacked widget for single/compare views
        self.view_stack = QWidget()
        stack_layout = QVBoxLayout(self.view_stack)
        stack_layout.setContentsMargins(0, 0, 0, 0)
        
        # Single preview
        self.single_preview = PreviewWidget("Preview")
        
        # Compare view
        self.compare_widget = SplitCompareWidget()
        self.compare_widget.hide()
        
        stack_layout.addWidget(self.single_preview)
        stack_layout.addWidget(self.compare_widget)
        
        layout.addWidget(self.view_stack, 1)
        
        # Placeholder
        self.placeholder = QLabel("Drop images here or click 'Select Images'")
        self.placeholder.setAlignment(Qt.AlignCenter)
        self.placeholder.setStyleSheet("color: #555555; font-size: 16px;")
        
        return panel
        
    def _connect_signals(self):
        """Connect all signals."""
        self.select_btn.clicked.connect(self._on_select_files)
        self.clear_btn.clicked.connect(self._on_clear_files)
        self.file_list.currentRowChanged.connect(self._on_file_selected)
        
        self.k_slider.valueChanged.connect(self._on_k_changed)
        self.tile_slider.valueChanged.connect(self._on_tile_changed)
        self.process_btn.clicked.connect(self._on_process)
        
        self.view_button_group.buttonClicked.connect(self._on_view_changed)
        self.compare_btn.clicked.connect(self._on_compare_toggled)
        
        self.select_all_btn.clicked.connect(self._select_all_outputs)
        self.deselect_all_btn.clicked.connect(self._deselect_all_outputs)
        
        # Connect checkbox changes to update export UI
        for cb in self.output_checkboxes.values():
            cb.stateChanged.connect(self._update_ui_state)
        
        self.export_btn.clicked.connect(self._on_export)
        
    def _select_all_outputs(self):
        for cb in self.output_checkboxes.values():
            cb.setChecked(True)
            
    def _deselect_all_outputs(self):
        for cb in self.output_checkboxes.values():
            cb.setChecked(False)
        
    def _on_k_changed(self, value):
        k = value / 10.0
        self.k_label.setText(f"{k:.1f}")
        
    def _on_tile_changed(self, value):
        self.tile_label.setText(str(value))
        
    def _on_select_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Images",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff);;All Files (*)"
        )
        if files:
            self._add_files(files)
            
    def _add_files(self, files):
        for f in files:
            if f not in self.file_paths:
                self.file_paths.append(f)
                item = QListWidgetItem(qta.icon('mdi.image', color='#6366F1'), Path(f).name)
                item.setData(Qt.UserRole, f)
                self.file_list.addItem(item)
        
        self._update_ui_state()
        
        if self.file_list.count() > 0 and self.file_list.currentRow() < 0:
            self.file_list.setCurrentRow(0)
            
    def _on_clear_files(self):
        self.file_paths.clear()
        self.processors.clear()
        self.file_list.clear()
        self.current_path = None
        self.single_preview.set_image(None)
        self._update_ui_state()
        
    def _on_file_selected(self, row):
        if row >= 0:
            item = self.file_list.item(row)
            path = item.data(Qt.UserRole)
            self.current_path = path
            self._update_preview()
            
    def _update_ui_state(self):
        has_files = len(self.file_paths) > 0
        has_processed = len(self.processors) > 0
        
        self.clear_btn.setEnabled(has_files)
        self.process_btn.setEnabled(has_files)
        self.export_btn.setEnabled(has_processed)
        
        # Show export mode options based on selected outputs
        selected = self._get_selected_outputs()
        if len(selected) > 1:
            self.export_mode_widget.show()
        else:
            self.export_mode_widget.hide()
            
    def _get_selected_outputs(self):
        """Get list of selected output types."""
        return [key for key, cb in self.output_checkboxes.items() if cb.isChecked()]
            
    def _update_preview(self):
        if self._compare_mode:
            return
            
        if self.current_path is None:
            self.single_preview.set_image(None)
            self.single_preview.set_title("No image selected")
            return
        
        img = None
        
        if self.current_view == 'original':
            img = cv2.imread(self.current_path, cv2.IMREAD_COLOR)
        elif self.current_path in self.processors:
            processor = self.processors[self.current_path]
            img = processor.get_output(self.current_view)
        
        if img is None and self.current_view != 'original':
            self.single_preview.set_image(None)
            if not self.processors:
                self.single_preview.set_title("No processed images available - click Process first")
            else:
                self.single_preview.set_title("Process this image first")
        else:
            self.single_preview.set_image(img)
            name = Path(self.current_path).stem if self.current_path else "Preview"
            self.single_preview.set_title(f"{name} - {self.current_view.replace('_', ' ').title()}")
        
        # Update preview parameters indicator
        self._update_preview_params_label()
        
    def _update_preview_params_label(self):
        """Update the label showing which parameters were used for current preview."""
        if self.current_path and self.current_path in self.processors:
            if self._last_processed_k is not None:
                current_k = self.k_slider.value() / 10.0
                current_tile = self.tile_slider.value()
                
                if current_k != self._last_processed_k or current_tile != self._last_processed_tile:
                    self.preview_params_label.setText(
                        f"⚠ Preview uses k={self._last_processed_k:.1f}, tile={self._last_processed_tile} "
                        f"(current: k={current_k:.1f}, tile={current_tile})"
                    )
                    self.preview_params_label.setStyleSheet("color: #F59E0B;")
                else:
                    self.preview_params_label.setText(f"Previewing with k={self._last_processed_k:.1f}, tile={self._last_processed_tile}")
                    self.preview_params_label.setStyleSheet("color: #666666;")
        else:
            self.preview_params_label.setText("")
    
    def _on_view_changed(self, button):
        self.current_view = button.property('view_id')
        self._update_preview()
        
    def _on_compare_toggled(self, checked):
        self._compare_mode = checked
        
        if checked:
            self.single_preview.hide()
            self.compare_widget.show()
            self.compare_widget.set_processors(self.processors)
            
            for btn in self.view_buttons.values():
                btn.setEnabled(False)
        else:
            self.compare_widget.hide()
            self.single_preview.show()
            
            for btn in self.view_buttons.values():
                btn.setEnabled(True)
                
            self._update_preview()
        
    def _on_process(self):
        if not self.file_paths:
            return
            
        self.progress_bar.show()
        self.progress_bar.setValue(0)
        self.process_btn.setEnabled(False)
        
        k = self.k_slider.value() / 10.0
        tile = self.tile_slider.value()
        
        self._process_queue = list(self.file_paths)
        self._process_next(k, tile)
        
    def _process_next(self, k, tile):
        if not self._process_queue:
            self.progress_bar.hide()
            self.process_btn.setEnabled(True)
            self.status_label.setText("Processing complete!")
            self._last_processed_k = k
            self._last_processed_tile = tile
            self._update_ui_state()
            self._update_preview()
            
            if self._compare_mode:
                self.compare_widget.set_processors(self.processors)
            return
            
        path = self._process_queue.pop(0)
        total = len(self.file_paths)
        current = total - len(self._process_queue)
        
        self.status_label.setText(f"Processing {current}/{total}...")
        
        self._current_thread = ProcessingThread(path, k, tile)
        self._current_thread.progress.connect(
            lambda p, m: self.progress_bar.setValue(int((current - 1) / total * 100 + p / total))
        )
        self._current_thread.finished.connect(lambda r: self._on_process_finished(r, k, tile))
        self._current_thread.error.connect(self._on_process_error)
        self._current_thread.start()
        
    def _on_process_finished(self, result, k, tile):
        self.processors[result['path']] = result['processor']
        self._process_next(k, tile)
        
    def _on_process_error(self, error):
        self.progress_bar.hide()
        self.process_btn.setEnabled(True)
        self.status_label.setText(f"Error: {error}")
        QMessageBox.critical(self, "Processing Error", error)
        
    def _on_export(self):
        if not self.processors:
            return
            
        selected_outputs = self._get_selected_outputs()
        
        if not selected_outputs:
            QMessageBox.warning(self, "Export", "Please select at least one output type.")
            return
            
        # Single output - save directly
        if len(selected_outputs) == 1:
            path = list(self.processors.keys())[0]
            processor = self.processors[path]
            base_name = Path(path).stem
            
            _, suffix = CrackProcessor.OUTPUT_TYPES[selected_outputs[0]]
            default_name = f"{base_name}{suffix}"
            
            save_path, _ = QFileDialog.getSaveFileName(
                self,
                "Save Image",
                default_name,
                "PNG Image (*.png);;JPEG Image (*.jpg);;All Files (*)"
            )
            
            if save_path:
                img = processor.get_output(selected_outputs[0])
                if img is not None:
                    # Use cv2 directly or move this logic to processor too
                    cv2.imwrite(save_path, img)
                    self.status_label.setText(f"Saved: {Path(save_path).name}")
                    logger.info(f"Saved single image: {save_path}")
                    QMessageBox.information(self, "Export Complete", f"Saved to:\n{save_path}")
        else:
            # Multiple outputs - folder or zip
            create_zip = self.export_zip_radio.isChecked()
            
            proc_list = [(p, self.processors[p]) for p in self.file_paths if p in self.processors]
            
            if not proc_list:
                QMessageBox.warning(self, "Export", "Please process the images first.")
                return
            
            if create_zip:
                # Save dialog for ZIP file
                zip_path, _ = QFileDialog.getSaveFileName(
                    self,
                    "Save ZIP Archive",
                    "crack_detection_results.zip",
                    "ZIP Archive (*.zip);;All Files (*)"
                )
                if not zip_path:
                    return
                out_dir = str(Path(zip_path).parent)
            else:
                # Directory picker for folder export
                out_dir = QFileDialog.getExistingDirectory(self, "Select Output Directory")
                if not out_dir:
                    return
                zip_path = None
            
            self.progress_bar.show()
            self.export_btn.setEnabled(False)
            
            self._export_thread = BatchExportThread(proc_list, out_dir, selected_outputs, zip_path)
            self._export_thread.progress.connect(lambda p, m: (
                self.progress_bar.setValue(p),
                self.status_label.setText(m)
            ))
            self._export_thread.finished.connect(self._on_export_finished)
            self._export_thread.error.connect(self._on_export_error)
            self._export_thread.start()
            
    def _on_export_finished(self, saved_files: list[str]) -> None:
        self.progress_bar.hide()
        self.export_btn.setEnabled(True)
        self.status_label.setText(f"Exported {len(saved_files)} files")
        
        if saved_files:
            # saved_files contains strings (paths)
            out_dir = Path(saved_files[0]).parent
            logger.info(f"Batch export finished. Output directory: {out_dir}")
            QMessageBox.information(self, "Export Complete", 
                f"Saved {len(saved_files)} files to:\n{out_dir}")
            
    def _on_export_error(self, error):
        self.progress_bar.hide()
        self.export_btn.setEnabled(True)
        self.status_label.setText(f"Export error: {error}")
        QMessageBox.critical(self, "Export Error", error)
        
    # Drag and drop
    @override
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            
    @override
    def dropEvent(self, event: QDropEvent) -> None:
        files = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'):
                files.append(path)
        if files:
            self._add_files(files)
            
    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._compare_mode:
            self._update_preview()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Load stylesheet
    stylesheet = load_stylesheet()
    app.setStyleSheet(stylesheet)
    
    # Set application font
    font = QFont('Segoe UI', 10)
    app.setFont(font)
    
    window = CrackThresholdApp()
    window.showMaximized()  # Open maximized
    
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
