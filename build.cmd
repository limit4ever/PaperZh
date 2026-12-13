@echo off
setlocal
cd /d "%~dp0"
python -m PyInstaller --noconfirm --onefile --windowed --icon paper.ico --name PaperZh --add-data "index.html;." --exclude-module numpy --exclude-module pandas --exclude-module matplotlib --exclude-module PIL --exclude-module scipy --exclude-module tkinter --exclude-module pymupdf.layout --exclude-module pymupdf4llm --exclude-module IPython --exclude-module pytest --exclude-module torch --exclude-module cv2 --exclude-module fontTools --exclude-module cryptography --exclude-module setuptools --exclude-module pkg_resources --exclude-module pydantic --exclude-module yaml --exclude-module lxml --exclude-module bs4 --exclude-module fitz --exclude-module openpyxl --exclude-module sqlalchemy --exclude-module wx --exclude-module PyQt5 --exclude-module PyQt6 app.py
exit /b %errorlevel%
