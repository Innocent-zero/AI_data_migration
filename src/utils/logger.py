import logging
import sys
from datetime import datetime
from typing import Optional
from colorama import Fore, Style, init

# Initialize colorama
init(autoreset=True)


class ColoredFormatter(logging.Formatter):
    """Custom formatter with color support"""
    
    COLORS = {
        'DEBUG': Fore.CYAN,
        'INFO': Fore.GREEN,
        'WARNING': Fore.YELLOW,
        'ERROR': Fore.RED,
        'CRITICAL': Fore.RED + Style.BRIGHT
    }
    
    def format(self, record):
        levelname = record.levelname
        if levelname in self.COLORS:
            record.levelname = f"{self.COLORS[levelname]}{levelname}{Style.RESET_ALL}"
        return super().format(record)


class MigrationLogger:
    """Centralized logging for migration operations"""
    
    def __init__(self, name: str = "MigrationSystem", log_file: Optional[str] = None, level: str = "INFO"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler with colors
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)
        console_formatter = ColoredFormatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler (no colors)
        if log_file:
            file_handler = logging.FileHandler(log_file, mode='w',encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_formatter = logging.Formatter(
                '%(asctime)s | %(levelname)s | %(name)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
    
    def info(self, message: str):
        self.logger.info(message)
    
    def debug(self, message: str):
        self.logger.debug(message)
    
    def warning(self, message: str):
        self.logger.warning(message)
    
    def error(self, message: str):
        self.logger.error(message)
    
    def critical(self, message: str):
        self.logger.critical(message)
    
    def section(self, title: str):
        separator = "=" * 80
        self.logger.info(f"\\n{separator}")
        self.logger.info(f"  {title}")
        self.logger.info(f"{separator}\\n")
    
    def subsection(self, title: str):
        self.logger.info(f"\\n--- {title} ---")
    
    def success(self, message: str):
        self.logger.info(f"✓ {message}")
    
    def failure(self, message: str):
        self.logger.error(f"✗ {message}")


# Global logger instance
logger = MigrationLogger()


def set_logger(log_file: Optional[str] = None, level: str = "INFO"):
    """Configure the global logger"""
    global logger
    logger = MigrationLogger(log_file=log_file, level=level)
    return logger
