# Darktable AutoRate

This project provides a quality assessment bridge for Darktable. It uses deep learning models (TOPIQ and LIQE) to evaluate images for technical sharpness and aesthetic appeal, assigning a star rating (1-5) directly to your Darktable library.

## File Structure

*   **lua/autorate.lua**: The bridge script for Darktable. It adds a side-panel widget in the lighttable view to trigger assessments.
*   **src/dt_rater_backend.py**: The core engine that runs on Python. It handles image resizing and model inference.
*   **src/utils/analyze.py**: A utility to generate statistical reports and charts from your rating data.
*   **tests/**: Contains the automated test suite and anonymized sample images.

## Prerequisites

*   **Python 3.12 or 3.13**: Required for the backend.
*   **uv**: Recommended for managing dependencies.
*   **Darktable**: The primary host application.
*   **ExifTool**: Required if you need to manipulate metadata.

## Setup

### 1. Backend Installation
Use `uv` to install the dependencies and create the virtual environment:

```bash
uv sync
```

This will create a `.venv` folder in the project root with PyTorch and the required quality assessment models.

### 2. Darktable Integration

#### Option A: One-Click Setup (Windows)
Run the following PowerShell script from the project root to automatically register the plugin in your Darktable configuration:

```powershell
# Setup script for Darktable AutoRate
# This script registers the Lua bridge in your Darktable configuration.

$LuaScript = Join-Path $PSScriptRoot "lua\autorate.lua"
if (-not (Test-Path $LuaScript)) {
    Write-Error "Could not find lua\autorate.lua. Please run this script from the project root."
    exit 1
}

# Format path for Lua (using forward slashes to avoid escape issues)
$AbsoluteLuaPath = (Get-Item $LuaScript).FullName.Replace("\", "/")
$RequireLine = "dofile ""$AbsoluteLuaPath"""

# Locate Darktable config
$DarktableConfigDir = Join-Path $env:LOCALAPPDATA "darktable"
$LuarcFile = Join-Path $DarktableConfigDir "luarc"

if (Test-Path $LuarcFile) {
    $Content = Get-Content $LuarcFile
    if ($Content -contains $RequireLine) {
        Write-Host "AutoRate is already registered in your luarc file."
    } else {
        Add-Content $LuarcFile "`n$RequireLine"
        Write-Host "Successfully added AutoRate to $LuarcFile."
    }
} else {
    Set-Content $LuarcFile "$RequireLine"
    Write-Host "Created $LuarcFile and registered AutoRate."
}

Write-Host "`nIntegration complete. Please restart Darktable to see the 'AutoRate' panel."
```

#### Option B: Manual Installation (Recommended for script_manager)
1.  Copy `lua/autorate.lua` into your Darktable `lua/` directory:
    `%LOCALAPPDATA%\darktable\lua\autorate.lua` (or `~/.config/darktable/lua/autorate.lua` on Linux/macOS)
2.  Add the following line to your `luarc` file:
    ```lua
    require "autorate"
    ```
3.  Restart Darktable. 
4.  **Important**: Open Darktable Preferences -> Lua Options and ensure the **Project Root Directory** points to your `dt-autorate` folder (e.g., `C:\path\to\dt-autorate`). This is necessary so the script can find your `.venv` and Python backend.

5.  You will see an "AI Evaluation" / "AutoRate" panel in the lighttable view.

## Usage

### In Darktable
1.  Select images in the lighttable.
2.  Use the "Model Balance" slider in the AutoRate panel to set your priority.
3.  Click "Rate Selected (AutoRate)".
4.  The script will export temporary JPGs, score them, and update your library.

### Command Line Interface
You can also run the rater manually:
```bash
uv run src/dt_rater_backend.py path/to/images --out_json results.json
```

To analyze existing results:
```bash
uv run src/utils/analyze.py results.json
```

## Maintenance & Testing
The project includes a tox-ready test suite. To run all verification tests:
```bash
uvx tox
```

## Packaging (Standalone EXE)

If you want to run the rater as a standalone executable (e.g., to use it on a machine without Python installed), you can package it using PyInstaller.

> [!IMPORTANT]
> The resulting executable will be **massive** (over 1GB) because it bundles the entire PyTorch runtime and CUDA libraries. On the first run, it will still download approximately 200MB of model weights to your local AppData folder.

### 1. Install PyInstaller
Ensure you have PyInstaller in your development environment:
```bash
uv add --dev pyinstaller
```

### 2. Build the Executable
Run the following command from the project root:
```bash
uv run pyinstaller --onefile --name dt_rater_backend --collect-all pyiqa --collect-all imagehash src/dt_rater_backend.py
```

### 3. Usage
The executable will be generated in the `dist/` directory. 
- You can move `dist/dt_rater_backend.exe` to your project root.
- To use it with Darktable, you would need to adjust the `lua/autorate.lua` script to point to the EXE instead of the Python venv (or simply use it as a CLI tool).

## Troubleshooting

If the panel does not appear or images are not being rated:
1.  **Check Logs**: Run Darktable from a terminal with the debug flag:
    ```bash
    darktable -d lua
    ```
2.  **Verify Path**: Ensure the "Project Root Directory" in Darktable preferences points to your project folder.
3.  **Model Downloads**: The first run may be slow as the Python backend downloads the TOPIQ/LIQE models (~200MB). Run `src/dt_rater_backend.py` manually once to ensure models are cached.

## Acknowledgements

- [json.lua](https://github.com/rxi/json.lua) (MIT License) - A lightweight JSON library for Lua.
