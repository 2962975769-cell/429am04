import os
import urllib.request
import zipfile
import argparse

MODEL_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
MODEL_FILENAME = "shape_predictor_68_face_landmarks.dat"
BZ2_FILENAME = "shape_predictor_68_face_landmarks.dat.bz2"

def download_model(models_dir=None):
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, MODEL_FILENAME)
    
    if os.path.exists(model_path):
        print(f"Model already exists at: {model_path}")
        return model_path
    
    print(f"Downloading dlib facial landmark model from {MODEL_URL}...")
    print("This may take a few minutes...")
    
    bz2_path = os.path.join(models_dir, BZ2_FILENAME)
    
    def progress_callback(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(100, downloaded * 100 / total_size)
        print(f"\rDownload progress: {percent:.1f}%", end="")
    
    try:
        urllib.request.urlretrieve(MODEL_URL, bz2_path, progress_callback)
        print("\nDownload completed!")
        
        print("Extracting model...")
        import bz2
        
        with bz2.open(bz2_path, 'rb') as f_in:
            with open(model_path, 'wb') as f_out:
                f_out.write(f_in.read())
        
        os.remove(bz2_path)
        
        print(f"Model successfully installed at: {model_path}")
        return model_path
        
    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("\nPlease download the model manually:")
        print(f"1. Download from: {MODEL_URL}")
        print(f"2. Extract the .bz2 file")
        print(f"3. Place 'shape_predictor_68_face_landmarks.dat' in the 'models/' directory")
        return None

def check_dependencies():
    missing_packages = []
    
    try:
        import cv2
        print("✓ opencv-python is installed")
    except ImportError:
        missing_packages.append("opencv-python")
        print("✗ opencv-python is not installed")
    
    try:
        import dlib
        print("✓ dlib is installed")
    except ImportError:
        missing_packages.append("dlib")
        print("✗ dlib is not installed")
    
    try:
        import numpy
        print("✓ numpy is installed")
    except ImportError:
        missing_packages.append("numpy")
        print("✗ numpy is not installed")
    
    try:
        import imutils
        print("✓ imutils is installed")
    except ImportError:
        missing_packages.append("imutils")
        print("✗ imutils is not installed")
    
    try:
        import scipy
        print("✓ scipy is installed")
    except ImportError:
        missing_packages.append("scipy")
        print("✗ scipy is not installed")
    
    try:
        import matplotlib
        print("✓ matplotlib is installed")
    except ImportError:
        missing_packages.append("matplotlib")
        print("✗ matplotlib is not installed")
    
    try:
        import PIL
        print("✓ pillow is installed")
    except ImportError:
        missing_packages.append("pillow")
        print("✗ pillow is not installed")
    
    try:
        import win32gui
        print("✓ pywin32 is installed")
    except ImportError:
        missing_packages.append("pywin32")
        print("✗ pywin32 is not installed (required for Windows window monitoring)")
    
    try:
        import psutil
        print("✓ psutil is installed")
    except ImportError:
        missing_packages.append("psutil")
        print("✗ psutil is not installed (required for process monitoring)")
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All required dependencies are installed!")
        return True

def main():
    parser = argparse.ArgumentParser(description='Setup Focus Companion')
    parser.add_argument('--check', action='store_true', help='Check dependencies only')
    parser.add_argument('--download', action='store_true', help='Download dlib model only')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("Focus Companion Setup")
    print("=" * 50)
    print()
    
    if args.check or not args.download:
        print("Checking dependencies...")
        print("-" * 30)
        check_dependencies()
        print()
    
    if args.download or not args.check:
        print("Setting up facial landmark model...")
        print("-" * 30)
        download_model()
        print()
    
    print("=" * 50)
    print("Setup complete!")
    print("=" * 50)
    print("\nTo run the application:")
    print("  python main.py          (GUI mode)")
    print("  python main.py --headless (Headless mode)")

if __name__ == '__main__':
    main()
