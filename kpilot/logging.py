import logging


class _DefaultStreamHandler(logging.StreamHandler):
    def emit(self, record):
        logger = logging.getLogger("kpilot")
        has_user_handler = any(handler is not self for handler in logger.handlers)
        if has_user_handler or (logger.propagate and logging.getLogger().handlers):
            return
        super().emit(record)


logger = logging.getLogger("kpilot")
if not logger.hasHandlers():
    logger.addHandler(_DefaultStreamHandler())
    logger.setLevel(logging.INFO)


def set_log_level(level):
    logger.setLevel(level)
