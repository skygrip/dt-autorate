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

if (-not (Test-Path $DarktableConfigDir)) {
    Write-Warning "Darktable configuration directory not found at $DarktableConfigDir."
    Write-Host "Please ensure Darktable is installed."
    exit 1
}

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
Write-Host "Tip: To see real-time logs and verify the AI bridge is working, start Darktable with:"
Write-Host "    darktable -d lua"
