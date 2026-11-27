@echo off
title GridPulse - Apache Spark Web UI Launcher
color 0B
echo ======================================================================
echo           GRIDPULSE: LIVE APACHE SPARK UI LAUNCHER
echo          Application: GridPulse-Team19-BDA-Spark-Pipeline
echo ======================================================================
echo.
echo Starting PySpark Session and binding Web UI to http://localhost:4040 ...
echo.

python launch_spark_ui.py

pause
