@echo off
chcp 936 >nul
cd /d %~dp0
title 手写识别

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有找到 Python。
    echo        请先安装 Python 3.10 或更高版本，安装时勾选 Add to PATH。
    echo        下载地址：https://www.python.org/downloads/
    pause
    exit /b 1
)

python -c "import torch" >nul 2>nul
if errorlevel 1 (
    echo [错误] Python 已安装，但缺少依赖。
    echo        请先双击运行「安装依赖.bat」，装完再启动本程序。
    pause
    exit /b 1
)

python -c "import webview" >nul 2>nul
if errorlevel 1 (
    echo [错误] 缺少 pywebview，请先运行「安装依赖.bat」。
    pause
    exit /b 1
)

reg query "HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" >nul 2>nul
if errorlevel 1 (
    reg query "HKCU\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" >nul 2>nul
    if errorlevel 1 (
        echo [提示] 没检测到 WebView2 运行时，界面可能打不开。
        echo        Win11 一般自带；Win10 请安装：
        echo        https://developer.microsoft.com/microsoft-edge/webview2/
        echo.
        pause
    )
)

echo 正在启动手写识别软件...
start "" pythonw.exe "%~dp0app.py"
exit /b 0
