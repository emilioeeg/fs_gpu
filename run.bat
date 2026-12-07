@echo off

call D:\ProgramData\Anaconda3\Scripts\activate.bat fs-gpu
cd /d D:\code\lib\fs_gpu
python app.py

pause