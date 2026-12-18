@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  CGB 분리수거 로봇 사용자 콘솔 실행 (#124)
rem  파일 탐색기에서 더블클릭하면 됩니다.
rem  - 처음 실행: 가상환경(.venv)을 만들고 필요한 패키지를 설치합니다 (몇 분).
rem  - 그다음부터: Pi 주소와 카메라 번호를 묻고 콘솔을 켭니다 (Enter = 기본값).
rem  - 이 창을 닫으면 콘솔이 꺼집니다. 끄기 전에 화면의 「안전하게 끄기」를 먼저 누르세요.
rem ============================================================

rem 기본값 (실측값이 바뀌면 여기만 고칩니다)
set "DEFAULT_PI=192.168.0.114:8001"
rem TODO: 실기 확인 필요 - CAM 1 번호는 컴퓨터·USB 포트마다 다릅니다 (12/7·12/8 이 노트북: 1번)
set "DEFAULT_CAM=1"
set "DEFAULT_ARM_CAM=3"
set "CONSOLE_PORT=8080"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title CGB 분리수거 로봇 콘솔

rem 저장소 맨 위 폴더로 이동 (이 파일은 main\ 안에 있음)
cd /d "%~dp0.."
if not exist "main\console\server.py" (
  echo [오류] 프로젝트 폴더를 찾을 수 없습니다: %CD%
  echo        이 파일을 프로젝트의 main 폴더 안에 둔 채로 실행해 주세요.
  goto :fail
)

rem 이미 켜져 있으면 브라우저만 엽니다
netstat -ano | findstr /r /c:":%CONSOLE_PORT% .*LISTENING" >nul
if not errorlevel 1 (
  echo 콘솔이 이미 켜져 있습니다. 브라우저만 엽니다: http://127.0.0.1:%CONSOLE_PORT%/
  start "" "http://127.0.0.1:%CONSOLE_PORT%/"
  "%SystemRoot%\System32\timeout.exe" /t 3 /nobreak >nul
  exit /b 0
)

rem ── 처음 한 번: 가상환경 만들기 ───────────────────────────────
if exist ".venv\Scripts\python.exe" goto :run
echo.
echo 처음 실행입니다. 가상환경(.venv)을 만들고 패키지를 설치합니다. 몇 분 걸립니다.
echo.
set "PYCMD="
py -3.12 --version >nul 2>&1 && set "PYCMD=py -3.12"
if not defined PYCMD (
  python --version 2>nul | findstr /c:"Python 3.12" >nul && set "PYCMD=python"
)
if not defined PYCMD (
  echo [오류] Python 3.12 를 찾을 수 없습니다.
  echo        python.org 에서 Python 3.12 를 설치하세요. 설치 첫 화면의 "Add python.exe to PATH" 를 꼭 체크합니다.
  goto :fail
)
%PYCMD% -m venv .venv || goto :setup_fail
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :setup_fail
rem numpy·onnxruntime 버전은 팀 고정값 (CLAUDE.md 5절). 바꾸지 않습니다
".venv\Scripts\python.exe" -m pip install numpy==1.26.4 opencv-python onnxruntime==1.19.2 pyyaml || goto :setup_fail
echo.
echo 설치를 마쳤습니다.

rem ── 실행 ──────────────────────────────────────────────────────
:run
echo.
echo ============================================================
echo   CGB 분리수거 로봇 콘솔
echo ============================================================
echo  Pi 와 같은 와이파이에 있어야 하고, CAM 1 이 이 컴퓨터에 꽂혀 있어야 합니다.
echo  아무것도 입력하지 않고 Enter 를 누르면 [ ] 안의 기본값을 씁니다.
echo.
set "PI="
set /p "PI=Pi 팔 시험 패널 주소 [%DEFAULT_PI%]: "
if "%PI%"=="" set "PI=%DEFAULT_PI%"
set "PI=%PI: =%"
set "CAM="
set /p "CAM=CAM 1 카메라 번호 [%DEFAULT_CAM%]: "
if "%CAM%"=="" set "CAM=%DEFAULT_CAM%"
set "CAM=%CAM: =%"
set "ARM_CAM="
set /p "ARM_CAM=암캠 카메라 번호 [%DEFAULT_ARM_CAM%] (-1=끄기): "
if "%ARM_CAM%"=="" set "ARM_CAM=%DEFAULT_ARM_CAM%"
set "ARM_CAM=%ARM_CAM: =%"
echo.
echo 콘솔을 켭니다. 브라우저가 열리면 등록키를 입력하세요.
echo 카메라 화면이 검게 나오면 화면 아래 '카메라 번호'·'암캠'에서 다른 번호를 고르면 됩니다.
echo 끝낼 때: 화면의 「안전하게 끄기」를 누른 뒤 이 창을 닫거나 Ctrl+C.
echo.
".venv\Scripts\python.exe" -m main.console --arm "%PI%" --camera %CAM% --arm-camera %ARM_CAM% --port %CONSOLE_PORT% %*
if errorlevel 1 goto :fail
exit /b 0

:setup_fail
echo.
echo [오류] 설치에 실패했습니다. 인터넷 연결을 확인하고 .venv 폴더를 지운 뒤 다시 실행해 주세요.
:fail
echo.
echo 이 창의 메시지를 확인한 뒤 아무 키나 누르면 닫힙니다.
pause >nul
exit /b 1
