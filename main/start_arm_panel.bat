@echo off
chcp 65001 >nul
setlocal
rem ============================================================
rem  팔 시험 패널 열기 (#124)
rem  팔 시험 패널(arm/arm_ui.py)은 노트북이 아니라 Raspberry Pi 에서 돕니다 (arm-ui 서비스, :8001).
rem  이 파일은 Pi 가 응답하는지 확인하고 브라우저로 엽니다.
rem  응답이 없으면 Pi 에 접속(ssh)해 다시 켤지 묻습니다. 다시 켜기는 패널이 꺼져 있을 때만 합니다.
rem ============================================================

rem 기본값 (바뀌면 여기만 고칩니다)
set "PI_HOST=192.168.0.114"
set "PI_USER=intel"
set "ARM_PORT=8001"
title 팔 시험 패널 (Pi)

set "PI="
set /p "PI=Pi 주소 [%PI_HOST%]: "
if "%PI%"=="" set "PI=%PI_HOST%"
set "PI=%PI: =%"
set "URL=http://%PI%:%ARM_PORT%/"

echo.
echo 팔 시험 패널 확인 중: %URL%
curl.exe -s -m 4 -o nul "%URL%api/state"
if not errorlevel 1 goto :open

echo.
echo [응답 없음] 팔 시험 패널에 연결할 수 없습니다. 확인할 것:
echo   1. Pi 전원이 켜져 있는지 (켠 뒤 1분쯤 기다려야 패널이 뜹니다)
echo   2. 이 컴퓨터와 Pi 가 같은 와이파이에 있는지
echo   3. Pi 주소가 맞는지 (지금: %PI%)
echo.
set "ANS="
set /p "ANS=Pi 에 접속해서 팔 시험 패널을 다시 켤까요? (Y/N) [N]: "
if defined ANS set "ANS=%ANS: =%"
if /i not "%ANS%"=="Y" goto :fail
echo.
echo Pi 에 접속합니다 (%PI_USER%@%PI%). 비밀번호를 물으면 Pi 비밀번호를 입력하세요.
rem restart_ui.sh 는 토크가 켜져 있거나 동작 중이면 다시 켜지 않습니다 (팔이 처지지 않게)
ssh -o ConnectTimeout=8 %PI_USER%@%PI% "bash ~/Recycling_RobotArm/arm/restart_ui.sh"
if errorlevel 1 (
  echo.
  echo [오류] 다시 켜지 못했습니다. 위 메시지를 확인하세요.
  goto :fail
)
"%SystemRoot%\System32\timeout.exe" /t 3 /nobreak >nul
curl.exe -s -m 4 -o nul "%URL%api/state"
if errorlevel 1 (
  echo [오류] 다시 켰지만 아직 응답이 없습니다. 잠시 뒤 이 파일을 다시 실행하세요.
  goto :fail
)

:open
echo 연결됨. 브라우저로 엽니다: %URL%
echo   - 처음엔 「팔 연결」을 눌러야 팔을 잡습니다. 그동안 팀 패널(:8000)은 멈춥니다.
echo   - 자세·속도·그리퍼 힘 같은 동작 설정은 이 패널에서 합니다 (사용자 콘솔에서는 바꾸지 않음).
echo   - 이 창은 닫아도 됩니다. 패널은 Pi 에서 계속 돕니다.
start "" "%URL%"
"%SystemRoot%\System32\timeout.exe" /t 8 /nobreak >nul
exit /b 0

:fail
echo.
echo 아무 키나 누르면 닫힙니다.
pause >nul
exit /b 1
