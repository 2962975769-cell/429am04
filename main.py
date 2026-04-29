import os
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.core import (
    setup_logging,
    get_logger
)
from src.config import (
    get_config,
    ConfigLoader
)
from src.services import FocusService


def parse_args():
    parser = argparse.ArgumentParser(
        description='桌面专注力伴侣 - 智能专注力辅助系统'
    )
    parser.add_argument(
        '--headless', 
        action='store_true', 
        help='运行在无界面模式'
    )
    parser.add_argument(
        '--config', 
        type=str, 
        default=None,
        help='配置文件路径'
    )
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='日志级别'
    )
    parser.add_argument(
        '--setup',
        action='store_true',
        help='运行环境检查和设置'
    )
    
    return parser.parse_args()


def run_setup():
    print("=" * 50)
    print("桌面专注力伴侣 - 环境设置")
    print("=" * 50)
    print()
    
    logger = get_logger()
    
    checks = []
    
    print("检查依赖...")
    try:
        import cv2
        print("  ✓ opencv-python")
        checks.append(True)
    except ImportError:
        print("  ✗ opencv-python (未安装)")
        checks.append(False)
    
    try:
        import dlib
        print("  ✓ dlib")
        checks.append(True)
    except ImportError:
        print("  ✗ dlib (未安装)")
        checks.append(False)
    
    try:
        import numpy
        print("  ✓ numpy")
        checks.append(True)
    except ImportError:
        print("  ✗ numpy (未安装)")
        checks.append(False)
    
    try:
        import imutils
        print("  ✓ imutils")
        checks.append(True)
    except ImportError:
        print("  ✗ imutils (未安装)")
        checks.append(False)
    
    try:
        import scipy
        print("  ✓ scipy")
        checks.append(True)
    except ImportError:
        print("  ✗ scipy (未安装)")
        checks.append(False)
    
    try:
        import matplotlib
        print("  ✓ matplotlib")
        checks.append(True)
    except ImportError:
        print("  ✗ matplotlib (未安装)")
        checks.append(False)
    
    try:
        import PIL
        print("  ✓ pillow")
        checks.append(True)
    except ImportError:
        print("  ✗ pillow (未安装)")
        checks.append(False)
    
    print()
    print("检查面部检测模型...")
    config = get_config()
    model_path = config.face_detection.shape_predictor_path
    
    if not os.path.isabs(model_path):
        base_dir = Path(__file__).parent
        model_path = str(base_dir / model_path)
    
    if os.path.exists(model_path):
        print(f"  ✓ 模型已存在: {model_path}")
        checks.append(True)
    else:
        print(f"  ✗ 模型不存在: {model_path}")
        print()
        print("请下载 dlib 面部关键点检测模型:")
        print(f"  1. 下载: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        print(f"  2. 解压后放置到: {os.path.dirname(model_path)}")
        checks.append(False)
    
    print()
    print("=" * 50)
    if all(checks):
        print("✓ 所有检查通过！")
    else:
        print("⚠ 部分检查未通过，请安装缺失的依赖")
    print("=" * 50)
    print()
    print("使用方法:")
    print("  python main.py          # GUI模式")
    print("  python main.py --headless  # 无界面模式")


def main():
    args = parse_args()
    
    if args.setup:
        run_setup()
        return
    
    log_level = args.log_level
    log_file = None
    
    try:
        base_dir = Path(__file__).parent
        log_dir = base_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        log_file = str(log_dir / f"focus_companion_{datetime.now().strftime('%Y%m%d')}.log")
    except:
        pass
    
    setup_logging(log_level=log_level, log_file=log_file)
    logger = get_logger()
    
    logger.info("=" * 50)
    logger.info("桌面专注力伴侣启动中...")
    logger.info("=" * 50)
    
    try:
        if args.config:
            loader = ConfigLoader()
            config = loader.load(args.config)
        else:
            config = get_config()
        
        logger.info("配置加载完成")
        
        service = FocusService(config)
        
        if args.headless:
            logger.info("运行在无界面模式")
            run_headless(service)
        else:
            run_gui(service)
            
    except Exception as e:
        logger.error(f"启动失败: {e}", exc_info=True)
        print(f"错误: {e}")
        sys.exit(1)


def run_headless(service: FocusService):
    logger = get_logger()
    
    logger.info("启动无界面监控...")
    
    if not service.initialize():
        logger.error("服务初始化失败")
        return
    
    if not service.start():
        logger.error("服务启动失败")
        return
    
    logger.info("监控已启动，按 Ctrl+C 停止")
    
    try:
        while True:
            status = service.get_status()
            
            logger.debug(
                f"状态: 专注={status.overall_focus_score:.2f}, "
                f"疲劳={status.fatigue_status.level.value}, "
                f"注意力={status.gaze_status.level.value}"
            )
            
            time.sleep(10)
            
    except KeyboardInterrupt:
        logger.info("\n收到停止信号...")
    finally:
        service.stop()
        logger.info("服务已停止")


def run_gui(service: FocusService):
    from src.ui import FocusServiceGUI
    
    logger = get_logger()
    logger.info("启动GUI界面...")
    
    try:
        gui = FocusServiceGUI(service)
        gui.run()
    except Exception as e:
        logger.error(f"GUI错误: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
