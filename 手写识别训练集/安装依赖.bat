@echo off
chcp 936 >nul
cd /d %~dp0
title 安装依赖

echo ============================================
echo   手写识别训练集 - 安装 Python 依赖
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有找到 Python。
    echo        请先安装 Python 3.10 或更高版本，安装时勾选 Add to PATH。
    echo        下载地址：https://www.python.org/downloads/
    pause
    exit /b 1
)

python --version
echo.
echo 正在安装依赖（使用清华镜像加速）...
echo 第一次安装可能需要几分钟，请耐心等待。
echo.

python -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 (
    echo.
    echo [失败] 依赖安装未成功。可手动执行：
    echo        python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo.
echo [完成] 依赖已安装。现在可以双击「启动手写识别.bat」运行软件。
pause
