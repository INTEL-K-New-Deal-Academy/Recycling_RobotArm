@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  캠 비전 패널 켜기 (#124)
rem  vision 패널(vision/cam_panel.py, D 담당)을 vision 표준 런처(python -m vision.launch)로 켭니다.
rem  카메라 번호·포트는 vision/config.yaml 의 vision_runtime 값을 씁니다 (번호가 다르면 패널 위쪽 버튼으로 바꿈).
rem  사용자 콘솔과 같은 카메라를 동시에 쓸 수 없습니다. 콘솔을 쓸 때는 CAM 1 패널을 켜지 마세요.
rem ============================================================

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
title 캠 비전 패널

cd /d "%~dp0.."
if not exist "vision\launch.py" (
  echo [오류] 프로젝트 폴더를 찾을 수 없습니다: %CD%
  echo        이 파일을 프로젝트의 main 폴더 안에 둔 채로 실행해 주세요.
  goto :fail
)
if not exist ".venv\Scripts\python.exe" (
  echo [오류] 가상환경 .venv 가 없습니다.
  echo        먼저 main\start_console.bat 을 한 번 실행하면 설치됩니다.
  goto :fail
)

echo.
echo ============================================================
echo   캠 비전 패널
echo ============================================================
echo   1. CAM 1 벨트 카메라  (http://127.0.0.1:8765)
echo   2. 로봇팔 카메라      (http://127.0.0.1:8766)
echo   3. 둘 다
echo.
set "SEL="
set /p "SEL=번호를 고르세요 [1]: "
if "%SEL%"=="" set "SEL=1"
set "SEL=%SEL: =%"
if "%SEL%"=="1" goto :cam1
if "%SEL%"=="2" goto :armcam
if "%SEL%"=="3" goto :dual
echo [오류] 1, 2, 3 중에서 고르세요.
goto :fail

:cam1
call :busy 8765 || goto :fail
call :busy 8080 warn
echo CAM 1 패널을 켭니다. 이 창을 닫으면 패널이 꺼집니다.
".venv\Scripts\python.exe" -m vision.launch panel --role cam1
goto :end

:armcam
call :busy 8766 || goto :fail
echo 로봇팔 카메라 패널을 켭니다. 이 창을 닫으면 패널이 꺼집니다.
".venv\Scripts\python.exe" -m vision.launch panel --role arm_cam
goto :end

:dual
call :busy 8765 || goto :fail
call :busy 8766 || goto :fail
call :busy 8080 warn
echo CAM 1 과 로봇팔 카메라 패널을 함께 켭니다. 이 창을 닫으면 두 패널이 모두 꺼집니다.
".venv\Scripts\python.exe" -m vision.launch dual
goto :end

rem 포트가 이미 쓰이고 있는지 확인: call :busy <포트> [warn]
:busy
netstat -ano | findstr /r /c:":%1 .*LISTENING" >nul
if errorlevel 1 exit /b 0
if "%2"=="warn" (
  echo [주의] 사용자 콘솔^(:8080^)이 켜져 있습니다. 콘솔이 CAM 1 을 쓰고 있으면 이 패널에서 카메라가 열리지 않습니다.
  exit /b 0
)
echo [알림] 포트 %1 이 이미 쓰이고 있습니다. 패널이 이미 켜져 있으면 브라우저로 엽니다: http://127.0.0.1:%1/
start "" "http://127.0.0.1:%1/"
exit /b 1

:end
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
echo 아무 키나 누르면 닫힙니다.
pause >nul
exit /b 1
