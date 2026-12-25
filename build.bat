@echo off
rem Windows build: Visual Studio cl.exe with /openmp and the MS-MPI SDK. Run from lab12_2.
setlocal
set "PF86=%ProgramFiles(x86)%"
if defined VCINSTALLDIR goto have_vc
set "VSWHERE=%PF86%\Microsoft Visual Studio\Installer\vswhere.exe"
for /f "delims=" %%i in ('call "%VSWHERE%" -latest -property installationPath') do set "VS=%%i"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || exit /b 1
:have_vc
if not defined MSMPI_INC set "MSMPI_INC=%PF86%\Microsoft SDKs\MPI\Include\"
if not defined MSMPI_LIB64 set "MSMPI_LIB64=%PF86%\Microsoft SDKs\MPI\Lib\x64\"
if not exist bin mkdir bin
for %%p in (hello_hybrid matvec_hybrid cg_hybrid) do (
    cl /nologo /O2 /openmp /W3 /D_CRT_SECURE_NO_WARNINGS /I "%MSMPI_INC%." /Fo"bin\\" src\%%p.c /Fe"bin\%%p.exe" /link /LIBPATH:"%MSMPI_LIB64%." msmpi.lib || exit /b 1
)
echo Built: bin\hello_hybrid.exe bin\matvec_hybrid.exe bin\cg_hybrid.exe
