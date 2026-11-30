@echo off
rem Runs every testbench in tb\ with Vivado XSim in batch mode and keeps one log per testbench
rem in docs\reports\sim_logs\.  Run it from anywhere; it changes to its own folder first.
setlocal
set "PATH=C:\AMDDesignTools\2025.2\Vivado\bin;%PATH%"
cd /d "%~dp0"
if not exist docs\reports\sim_logs mkdir docs\reports\sim_logs
if exist .sim rmdir /s /q .sim
mkdir .sim
cd .sim

if exist rtl.f del rtl.f
for %%F in (..\rtl\*.v) do echo %%F>> rtl.f

set TBS=tb_matvec_all tb_rmsnorm tb_rope tb_attn_head tb_attn_unit tb_ffn_gate tb_residual_add tb_wstore tb_linear tb_attn_half tb_ffn_half tb_llm_top

for %%T in (%TBS%) do (
  echo ===== %%T =====
  copy /Y rtl.f files.f > nul
  echo ..\tb\%%T.v>> files.f
  call xvlog -f files.f > ..\docs\reports\sim_logs\%%T.compile.log 2>&1
  call xelab -debug off %%T -s snap_%%T >> ..\docs\reports\sim_logs\%%T.compile.log 2>&1
  call xsim snap_%%T -R -log ..\docs\reports\sim_logs\%%T.log > nul 2>&1
  findstr /C:"PASS" /C:"FAIL" /C:"MISMATCH" ..\docs\reports\sim_logs\%%T.log
)

cd ..
echo.
echo Done. Logs are in docs\reports\sim_logs\
endlocal
