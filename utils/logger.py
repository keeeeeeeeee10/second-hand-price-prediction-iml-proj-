"""
Logger 工具模块
解决 loguru 在非交互式环境中导入卡住的问题
"""
import os
import sys

# 在导入 loguru 之前设置环境变量
os.environ['NO_COLOR'] = '1'
os.environ['TERM'] = 'dumb'
os.environ['FORCE_COLOR'] = '0'

# 尝试禁用 IPython 检测
try:
    # 如果 IPython 已经导入，设置一些属性
    import IPython
    IPython.core.interactiveshell.InteractiveShell.colors = 'NoColor'
except:
    pass

# 现在导入 loguru
from loguru import logger as _logger

# 移除默认 handler 并重新配置
_logger.remove()
_logger.add(
    sys.stderr,
    colorize=False,
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}"
)

# 导出 logger
logger = _logger

