--[[
  Darktable AutoRate Bridge
  Integrates neural image quality assessment (PyIQA) into the Darktable workflow.
]]

local dt = require "darktable"
local du = require "lib/dtutils"

-- Ensure local script and lib directories are included in Lua package.path
local script_dir = debug.getinfo(1).source:sub(2):match("(.*[/\\])") or "./"
if not package.path:find(script_dir, 1, true) then
  package.path = script_dir .. "?.lua;" .. script_dir .. "lib/?.lua;" .. script_dir .. "../?.lua;" .. package.path
end

local json = require "lib/json"

local MODULE_NAME = "autorate"
du.check_min_api_version("7.0.0", MODULE_NAME)

-- Seed random number generator to avoid session ID collisions
math.randomseed(os.time())

local script_data = {}
script_data.metadata = {
  name = "AutoRate",
  purpose = "Automatically rate images via Quality Assessment (PyIQA)",
  author = "SkyGrip",
}

-- Internal state
local AI_DATA = {}
local RATER = {
    module_installed = false,
    plugin_display_views = {
      [dt.gui.views.lighttable] = {"DT_UI_CONTAINER_PANEL_LEFT_CENTER", 20}
    }
}

-- Path Resolution Logic
-- This function identifies the .venv and backend script based on the Project Root.
-- It handles OS-specific path separators and executable naming conventions.
local function get_project_paths()
  local root = dt.preferences.read(MODULE_NAME, "project_root", "string")
  if root == "" or root == nil then
     -- Fallback to a relative path from the script itself if preference is missing
     local s_dir = debug.getinfo(1).source:sub(2):match("(.*[/\\])") or "./"
     root = s_dir .. ".."
  end
  
  local venv_path, script_path
  if dt.configuration.running_os == "windows" then
    venv_path = root .. "\\.venv\\Scripts\\python.exe"
    script_path = root .. "\\src\\dt_rater_backend.py"
  else
    venv_path = root .. "/.venv/bin/python"
    script_path = root .. "/src/dt_rater_backend.py"
  end
  
  return venv_path, script_path
end

-- Janitor: Perform a one-time sweep of orphaned session folders at startup
-- Cleans up both legacy 'dt_ai_' and now 'autorate_' temporary directories.
local tmp_root = dt.configuration.tmp_dir
if dt.configuration.running_os == "windows" then
  os.execute("for /d %i in (\"" .. tmp_root:gsub("/", "\\") .. "\\autorate_*\") do rd /s /q \"%i\"")
else
  os.execute("rm -rf " .. tmp_root .. "/autorate_*")
end

-- Register Preferences
dt.preferences.register(MODULE_NAME, "project_root", "string", "Project Root Directory", "Full path to the dt-autorate project folder", "")
dt.preferences.register(MODULE_NAME, "balance", "float", "Model Balance", "Weight between LIQE and TOPIQ-IAA", 0.6, 0.0, 1.0, 0.0, 1.0)
dt.preferences.register(MODULE_NAME, "save_to_desc", "bool", "Save to Description", "Append scores and hashes to image description", false)
dt.preferences.register(MODULE_NAME, "auto_consolidate", "bool", "Mark lower-quality duplicates", "Mark all but the highest-scored duplicate yellow", false)
dt.preferences.register(MODULE_NAME, "dist_threshold", "integer", "Duplicate Sensitivity", "Hamming distance threshold for duplicates", 14, 0, 64, 0, 64)
dt.preferences.register(MODULE_NAME, "time_window", "integer", "Duplicate Grouping Window", "Time in seconds to consider grouping identical shots", 300, 0, 1000000, 0, 1000000)

-- UI: Register info field in "Image Information" panel
dt.gui.libs.metadata_view.register_info("Quality Evaluation", function(image)
  local data = AI_DATA[image.id]
  if data then
    if data.liqe and data.topiq then
      return string.format("Score: %.2f (LIQE: %.2f | TOPIQ: %.2f)", data.score or 0, data.liqe, data.topiq)
    else
      return string.format("Score: %.2f", data.score or 0)
    end
  end
  return "Not evaluated"
end)

-- Core Processing Logic
local function hamming_distance(h1, h2)
  if not h1 or not h2 or #h1 ~= #h2 then return 99 end
  local dist = 0
  for i = 1, #h1 do
    local c1 = tonumber(h1:sub(i,i), 16)
    local c2 = tonumber(h2:sub(i,i), 16)
    local xor = (c1 ~ c2)
    while xor > 0 do
      if (xor & 1) > 0 then dist = dist + 1 end
      xor = xor >> 1
    end
  end
  return dist
end

-- Burst Consolidation Logic
-- Detects "Burst" sequences by comparing image hashes and timestamps.
-- This helps in identifying the best frame in a rapid-fire sequence of identical shots.
local function get_timestamp(img)
  local dt_str = img.exif_datetime_taken
  if not dt_str or dt_str == "" then return 0 end
  local y, m, d, hh, mm, ss = dt_str:match("(%d+)[%:-](%d+)[%:-](%d+)[T ](%d+):(%d+):(%d+)")
  if not y then return 0 end
  return os.time({year=y, month=m, day=d, hour=hh, min=mm, sec=ss})
end

local function consolidate_bursts(selection)
  local selection = selection or dt.gui.selection()
  if #selection == 0 then return end
  
  table.sort(selection, function(a, b)
    local ta, tb = get_timestamp(a), get_timestamp(b)
    if ta == tb then return a.id < b.id end
    return ta < tb
  end)

  local groups = {}
  local count = 0
  local DIST_THRESHOLD = dt.preferences.read(MODULE_NAME, "dist_threshold", "integer") or 14
  local TIME_WINDOW = dt.preferences.read(MODULE_NAME, "time_window", "integer") or 300

  for _, img in ipairs(selection) do
    img.yellow = false  -- Clear existing markers to ensure fresh state
    local data = AI_DATA[img.id]
    if data and data.phash and data.dhash then
      local img_time = get_timestamp(img)
      local joined = false
      
      local min_p = 99
      local min_d = 99
      
      for i = #groups, 1, -1 do
        local g = groups[i]
        if (img_time - g.last_time) > TIME_WINDOW then break end
        
        local p_dist = hamming_distance(data.phash, g.phash)
        local d_dist = hamming_distance(data.dhash, g.dhash)
        
        if p_dist < min_p then min_p = p_dist end
        if d_dist < min_d then min_d = d_dist end
        
        if p_dist <= DIST_THRESHOLD or d_dist <= DIST_THRESHOLD then
          -- Move-to-End strategy: keep the list sorted by last_time
          table.remove(groups, i)
          table.insert(g.imgs, img)
          g.last_time = img_time
          -- Chain hashes to the newest frame in the burst to handle panning drift
          g.phash = data.phash
          g.dhash = data.dhash
          table.insert(groups, g)
          joined = true
          break
        end
      end
      
      if not joined then 
        table.insert(groups, { phash = data.phash, dhash = data.dhash, imgs = {img}, last_time = img_time }) 
      end
    end
  end
  
  for _, g in ipairs(groups) do
    if #g.imgs > 1 then
      table.sort(g.imgs, function(a, b)
        local sa = (AI_DATA[a.id] and AI_DATA[a.id].score) or 0
        local sb = (AI_DATA[b.id] and AI_DATA[b.id].score) or 0
        return sa > sb
      end)
      for i=2, #g.imgs do
        g.imgs[i].yellow = true 
        count = count + 1
      end
    end
  end
  if count > 0 then dt.print(string.format("AutoRate: Marked %d duplicates yellow.", count)) end
end

-- Image Exporter Configuration
-- We export to a 1200px baseline to match the AI model's training density.
local function get_exporter()
  local size = 1200
  local exporter = dt.new_format("jpeg")
  exporter.quality = 90
  exporter.max_height = size
  exporter.max_width = size
  return exporter
end

local function run_ai_rater()
  local selection = dt.gui.selection()
  if #selection == 0 then
    dt.print("AutoRate: No images selected.")
    return
  end

  local images_to_rate = selection
  local job = dt.gui.create_job("Quality Assessment", true)
  job.percent = 0

  local session_id = "autorate_" .. math.random(100000, 999999)
  local session_dir = dt.configuration.tmp_dir .. "/" .. session_id
  
  -- Clean path for OS-specific execution
  local os_session_dir = (dt.configuration.running_os == "windows") and session_dir:gsub("/", "\\") or session_dir
  local mk_cmd = (dt.configuration.running_os == "windows") and "mkdir " or "mkdir -p "
  os.execute(mk_cmd .. "\"" .. os_session_dir .. "\"")

  local function cleanup_session()
    if os_session_dir and os_session_dir ~= "" then
      local rm_cmd = (dt.configuration.running_os == "windows") and "rd /s /q " or "rm -rf "
      os.execute(rm_cmd .. "\"" .. os_session_dir .. "\"")
    end
    if job and job.valid then
      job.percent = 1
      job.valid = false
    end
  end

  local exporter = get_exporter()
  local img_map = {}
  local results_json = session_dir .. "/results.json"

  local f = io.open(results_json, "w")
  if not f then
    dt.print_error("AutoRate: Failed to create session results file.")
    cleanup_session()
    return
  end

  f:write("[\n")
  for i, img in ipairs(images_to_rate) do
    if not job.valid then break end
    local tmp_name = string.format("img_%d.jpg", img.id)
    local tmp_path = session_dir .. "/" .. tmp_name
    exporter:write_image(img, tmp_path)
    img_map[tmp_name] = img
    local sep = (i == #images_to_rate) and "" or ","
    f:write("  \"" .. tmp_path:gsub("\\", "\\\\") .. "\"" .. sep .. "\n")
    job.percent = (i / #images_to_rate) * 0.5
  end
  f:write("]")
  f:close()

  if not job.valid then
    cleanup_session()
    return
  end

  local venv_py, backend_script = get_project_paths()
  local balance = dt.preferences.read(MODULE_NAME, "balance", "float")
  local cmd = string.format("\"%s\" \"%s\" --json \"%s\" --out_json \"%s\" --balance %.2f --workers 0", venv_py, backend_script, results_json, results_json, balance)
  -- Windows cmd.exe /c strips outer quotes when multiple quoted arguments are present; wrap in extra outer quotes
  if dt.configuration.running_os == "windows" then
    cmd = '"' .. cmd .. '"'
  end
  
  dt.print("AutoRate: Background analysis in progress...")
  
  local res1 = os.execute(cmd)
  local success = (res1 == true or res1 == 0)
  
  if not success then
    dt.print_error("AutoRate: Backend failed. Check Project Root.")
    cleanup_session()
    return
  end
  
  local res_f = io.open(results_json, "r")
  if res_f then
    local content = res_f:read("*all")
    res_f:close()
    local save_to_desc = dt.preferences.read(MODULE_NAME, "save_to_desc", "bool")
    dt.print(string.format("AutoRate: Processing results (Save to Desc: %s)", tostring(save_to_desc)))
    
    local status, results = pcall(json.decode, content)
    if not status then
      dt.print_error("AutoRate: Failed to parse results JSON: " .. tostring(results))
      cleanup_session()
      return
    end

    for filename, data in pairs(results) do
      local img = img_map[filename]
      if img then
        img.rating = tonumber(data.rating)
        AI_DATA[img.id] = {
          score = tonumber(data.score),
          liqe = tonumber(data.liqe_score),
          topiq = tonumber(data.topiq_iaa),
          phash = data.phash,
          dhash = data.dhash
        }
        if save_to_desc == true then
          local ai_tag = string.format("[AutoRate Score: %.2f | TOPIQ_IAA: %s | LIQE: %s]", tonumber(data.score), tostring(data.topiq_iaa), tostring(data.liqe_score))
          local current_desc = img.description or ""
          local pattern = "%[AutoRate Score:.-%]"
          
          if string.find(current_desc, pattern) then
            img.description = string.gsub(current_desc, pattern, ai_tag, 1)
          else
            if current_desc ~= "" then
              img.description = ai_tag .. " | " .. current_desc
            else
              img.description = ai_tag
            end
          end
        end
      end
    end
    if dt.preferences.read(MODULE_NAME, "auto_consolidate", "bool") then consolidate_bursts(selection) end
    dt.print("AutoRate: Evaluation complete.")
  end

  cleanup_session()
end

-- UI
local saved_bal = dt.preferences.read(MODULE_NAME, "balance", "float") or 0.6
local bal_sel = 3
if saved_bal <= 0.05 then bal_sel = 1
elseif saved_bal <= 0.35 then bal_sel = 2
elseif saved_bal <= 0.65 then bal_sel = 3
elseif saved_bal <= 0.85 then bal_sel = 4
else bal_sel = 5 end

local saved_dist = dt.preferences.read(MODULE_NAME, "dist_threshold", "integer") or 14
local dist_sel = 3
if saved_dist <= 2 then dist_sel = 1
elseif saved_dist <= 8 then dist_sel = 2
elseif saved_dist <= 14 then dist_sel = 3
elseif saved_dist <= 20 then dist_sel = 4
else dist_sel = 5 end

local saved_time = dt.preferences.read(MODULE_NAME, "time_window", "integer") or 300
local time_sel = 4
if saved_time > 18000 then time_sel = 1
elseif saved_time <= 10 then time_sel = 2
elseif saved_time <= 60 then time_sel = 3
elseif saved_time <= 300 then time_sel = 4
else time_sel = 5 end

local rater_button = dt.new_widget("button"){ label = "Rate Selected (AutoRate)", clicked_callback = function() run_ai_rater() end }
local save_desc_check = dt.new_widget("check_button"){ label = "Save scores to Description", value = dt.preferences.read(MODULE_NAME, "save_to_desc", "bool"), clicked_callback = function(self) dt.preferences.write(MODULE_NAME, "save_to_desc", "bool", self.value) end }
local auto_mark_check = dt.new_widget("check_button"){
  label = "Mark lower-quality duplicates yellow",
  tooltip = "Groups identical burst shots and marks all but the highest-rated one yellow",
  value = dt.preferences.read(MODULE_NAME, "auto_consolidate", "bool"),
  clicked_callback = function(self) dt.preferences.write(MODULE_NAME, "auto_consolidate", "bool", self.value) end
}
local balance_combo = dt.new_widget("combobox"){
  label = "Model Balance",
  tooltip = "Bias toward Technical Merit (LIQE) vs. Artistic Composition (TOPIQ-IAA)",
  "Pure TOPIQ-IAA", "Lean TOPIQ-IAA (0.3)", "60/40 (Balanced)", "Lean LIQE (0.7)", "Pure LIQE",
  selected = bal_sel,
  changed_callback = function(self)
    local vals = {0, 0.3, 0.6, 0.7, 1}
    dt.preferences.write(MODULE_NAME, "balance", "float", vals[self.selected])
  end
}
local sensitivity_combo = dt.new_widget("combobox"){
  label = "Duplicate Sensitivity",
  tooltip = "How identical photos must be to be grouped (bits in Hamming Distance)",
  "Very Strict (2 bits)", "Strict (8 bits)", "Balanced (14 bits)", "Aggressive (20 bits)", "Very Aggressive (26 bits)",
  selected = dist_sel,
  changed_callback = function(self)
    local vals = {2, 8, 14, 20, 26}
    dt.preferences.write(MODULE_NAME, "dist_threshold", "integer", vals[self.selected])
  end
}
local time_combo = dt.new_widget("combobox"){
  label = "Duplicate Time Window",
  tooltip = "Consider photos as duplicates only if taken within this time of each other",
  "Disabled (Any Time)", "10 Seconds", "1 Minute", "5 Minutes", "30 Minutes",
  selected = time_sel,
  changed_callback = function(self)
    local vals = {9999999, 10, 60, 300, 1800}
    dt.preferences.write(MODULE_NAME, "time_window", "integer", vals[self.selected])
  end
}

local GUI_CONTAINER = dt.new_widget("box"){ orientation = "vertical", save_desc_check, auto_mark_check, balance_combo, sensitivity_combo, time_combo, rater_button }

-- Module
local function install_module()
  if not RATER.module_installed then
    dt.register_lib(MODULE_NAME, "AutoRate", true, false, RATER.plugin_display_views, GUI_CONTAINER)
    RATER.module_installed = true
  end
end

if dt.gui.current_view().id == "lighttable" then
  install_module()
else
  dt.register_event(MODULE_NAME, "view-changed", function(event, old_view, new_view)
    if new_view.name == "lighttable" then install_module() end
  end)
end
