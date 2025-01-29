import logging
from typing import override

from colorama import Fore, Style, init

# enables closs-platform support
init(autoreset=True)


class ColorFormatter(logging.Formatter):
    # Define colors for log levels
    COLORS: dict[str, str] = {
        "DEBUG": Fore.BLUE,
        "INFO": Fore.GREEN,
        "WARNING": Fore.YELLOW,
        "ERROR": Fore.RED,
        "CRITICAL": Style.BRIGHT + Fore.RED,
    }

    @override
    def format(self, record: logging.LogRecord) -> str:
        log_color = self.COLORS.get(record.levelname, "")
        record.msg = f"{log_color}{record.msg}{Style.RESET_ALL}"
        return super().format(record)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create a logger with colored output.
    :param name: Name of the logger (typically __name__).
    :param level: Logging level (default: INFO).
    :return: Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding handlers multiple times
    if not logger.hasHandlers():
        # Create a console handler with color support
        console_handler = logging.StreamHandler()
        formatter = ColorFormatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        console_handler.setFormatter(formatter)

        # Add the handler and set the level
        logger.addHandler(console_handler)
        logger.setLevel(level)

    return logger
