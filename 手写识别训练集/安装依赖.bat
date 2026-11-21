@echo off
chcp 936 >nul
cd /d "%~dp0"
echo ============================================
echo   手写识别软件 - 安装 Python 依赖
echo ============================================
echo.
python --version
if errorlevel 1 (
    echo [错误] 没有找到 Python，请先安装 Python 3.10 或更高版本。
    pause
    exit /b 1
)
echo.
echo 正在安装依赖（使用清华镜像，首次约需几分钟）...
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo [失败] 依赖安装未成功，请检查网络或手动执行：
    echo   python -m pip install -r requirements.txt
) else (
    echo.
    echo [完成] 依赖已安装，双击“启动手写识别.bat”即可运行。
)
pause
