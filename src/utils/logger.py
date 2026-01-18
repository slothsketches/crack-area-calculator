"""
Logging configuration for the Crack Threshold application.
Provides structured logging with file and console output.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
import pathlib
from typing import Optional


class AppLogger:
    """Centralized logging configuration for the application."""
    
    _instance: Optional[AppLogger] = None
    _initialized: bool = False
    
    def __new__(cls) -> AppLogger:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self) -> None:
        if AppLogger._initialized:
            return
        AppLogger._initialized = True
        
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """Configure logging handlers and formatters."""
        # Create logs directory
        log_dir = pathlib.Path("./logs/")
        log_dir.mkdir(exist_ok=True)
        
        # Log filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f'crack_threshold_{timestamp}.log'
        
        # Root logger
        self.logger = logging.getLogger('crack_threshold')
        self.logger.setLevel(logging.DEBUG)
        
        # Prevent duplicate handlers
        if self.logger.handlers:
            return
        
        # File handler - detailed logging
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        
        # Console handler - important messages only
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter(
            '%(levelname)-8s | %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info(f"Logging initialized. Log file: {log_file}")
    
    @classmethod
    def get_logger(cls, name: str = 'crack_threshold') -> logging.Logger:
        """Get a logger instance with the given name."""
        cls()  # Ensure initialization
        return logging.getLogger(name)


def get_logger(name: str = 'crack_threshold') -> logging.Logger:
    """Convenience function to get a logger."""
    return AppLogger.get_logger(name)
