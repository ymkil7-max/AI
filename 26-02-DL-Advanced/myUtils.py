import builtins
import logging
from datetime import datetime

# 1. 원본 print 함수 보관
_orig_print = builtins.print

def init_logging():
    """print문과 Ultralytics 로거에 타임스탬프를 적용하는 초기화 함수"""
    
    # 2. 전역 print 함수 재정의 (모든 파일에 적용되도록 builtins.print 교체)
    def custom_print(*args, **kwargs):
        ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        _orig_print(f"[{ts}]", *args, **kwargs)

    builtins.print = custom_print

    # 3. Ultralytics 기본 로거에 타임스탬프 포맷터 주입
    try:
        from ultralytics.utils import LOGGER
        formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        for handler in LOGGER.handlers:
            handler.setFormatter(formatter)
    except ImportError:
        # ultralytics가 설치되어 있지 않거나 사용하지 않는 환경 대비
        pass