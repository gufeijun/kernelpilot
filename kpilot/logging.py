import logging

logger = logging.getLogger("kpilot")
logger.addHandler(logging.NullHandler())


def set_log_level(level):
    logger.setLevel(level)
