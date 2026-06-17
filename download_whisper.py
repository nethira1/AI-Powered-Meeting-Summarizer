import urllib.request
import json
import zipfile
import os
import shutil

repo = "ggerganov/whisper.cpp"
api_url = f"https://api.github.com/repos/{repo}/releases/latest"

req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as response:
    data = json.loads(response.read())
    assets = data.get('assets', [])
    download_url = None
    for asset in assets:
        if 'whisper-bin-x64.zip' in asset['name']:
            download_url = asset['browser_download_url']
            break

if download_url:
    print(f"Downloading from {download_url}...")
    zip_path = "whisper-bin.zip"
    urllib.request.urlretrieve(download_url, zip_path)
    print("Download complete. Extracting...")
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("whisper_temp")
    
    # whisper.cpp/main.exe was a directory
    if os.path.exists("whisper.cpp/main.exe"):
        shutil.rmtree("whisper.cpp/main.exe", ignore_errors=True)
    
    # find main.exe
    main_exe_path = None
    for root, dirs, files in os.walk("whisper_temp"):
        if "main.exe" in files:
            main_exe_path = os.path.join(root, "main.exe")
            break
            
    if main_exe_path:
        shutil.copy(main_exe_path, "whisper.cpp/main.exe")
        print("Successfully copied main.exe to whisper.cpp/main.exe")
    else:
        print("main.exe not found in zip")
else:
    print("Could not find download URL")
