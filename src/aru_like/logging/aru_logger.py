import logging

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme


def setup_logging(level: int = logging.INFO) -> None:
    """Configure the root logger with Rich – call once at startup."""
    console = Console(
        color_system="auto",
        theme=Theme(
            {
                "logging.time": "bold #FFD700",
                "logging.level.info": "bold green",
                "logging.level.warning": "bold yellow",
                "logging.level.error": "bold red",
                "logging.level.debug": "bold magenta",
                "logging.path.filename": "bold bright_blue",
                "logging.path.directory": "grey66",
            }
        ),
    )
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[
            RichHandler(
                rich_tracebacks=True,
                console=console,
                show_time=True,
                show_level=True,
                show_path=True,
            )
        ],
    )


def get_logger(name: str, level: int | None = None) -> logging.Logger:
    """
    Obtain a logger by name.
    :param name: Usually __name__.
    :param level: Optional override for this specific logger.
    """
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(level)
    # No additional handlers! Let propagation do the work.
    return logger
