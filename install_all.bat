@echo off
echo Installing LTX-2 Video dependencies (Intel XPU / Arc)...
echo.
echo Step 1: PyTorch XPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
echo.
echo Step 2: Intel Extension for PyTorch
pip install intel-extension-for-pytorch --extra-index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
echo.
echo Step 3: Other dependencies
pip install -r requirements.txt
echo.
echo Setup complete. Press any key to close.
pause
