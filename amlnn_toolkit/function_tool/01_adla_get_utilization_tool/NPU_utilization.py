#!/usr/bin/env python3

import subprocess
import re
import argparse
try:
    import curses
except Exception:
    curses = None
import time
import traceback
import os
import platform
import sys

__version__ = "1.3"

logo = [
    r"                   __            _     ",
    r"  ____ _____ ___  / /___  ____ _(_)____",
    r" / __ `/ __ `__ \/ / __ \/ __ `/ / ___/",
    r"/ /_/ / / / / / / / /_/ / /_/ / / /__  ",
    r"\__,_/_/ /_/ /_/_/\____/\__, /_/\___/  ",
    r"                       /____/          "
]

ADLA_SYSFS_ROOT = "/sys/class/adla"
SOC_C302 = "/proc/mbp/adla_utilization"
NN_LOADING_C302 = "/proc/mbp/adla_nn_loading"    # to do, not support for C302.

# Cached ADLA device names and debug node paths. Devices are discovered at runtime
# so adla0/adla1/... are all monitored instead of hardcoding a single instance.
_adla_devices_cache = None
_utilization_nodes_cache = None
_nn_loading_nodes_cache = None

# Detection System Architecture
def detect_architecture():
    """Detect system architecture and return True if arm64, False if x86."""
    machine = platform.machine().lower()
    return machine in ['aarch64', 'arm64', 'armv8l']

# Global variable: Whether it is an arm64 architecture
IS_ARM64 = detect_architecture()

# Selected ADB serial when monitoring from a host PC. None means local/on-device.
ADB_SERIAL = None
ADB_ROOT_WAIT_SEC = 20

# CPU statistics cache, used to avoid waiting for each call
_cpu_stats_cache = None
_cpu_stats_cache_time = 0

def run_adb(args, use_serial=True, timeout=None):
    """Run an adb command, optionally targeting the selected device serial."""
    cmd = ["adb"]
    if use_serial and ADB_SERIAL:
        cmd += ["-s", ADB_SERIAL]
    cmd += list(args)
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )

def _decode_output(data):
    return (data or b"").decode(errors="ignore").strip()

def list_adb_devices():
    """Return ADB devices as [{'serial': ..., 'state': ...}, ...]."""
    try:
        p = subprocess.run(
            ["adb", "devices"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        print("Error: adb not found. Please install Android platform-tools and ensure adb is in PATH.")
        sys.exit(1)

    devices = []
    out = _decode_output(p.stdout)
    for line in out.splitlines():
        line = line.strip()
        if not line or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        devices.append({"serial": parts[0], "state": parts[1]})
    return devices

def _print_adb_devices(devices, title):
    print(title)
    for idx, dev in enumerate(devices, 1):
        print(f"  [{idx}] {dev['serial']}    {dev['state']}")

def select_adb_serial(requested_serial=None):
    """Select which ADB device to monitor. Prompt when multiple devices are present."""
    devices = list_adb_devices()
    ready = [d for d in devices if d["state"] == "device"]
    unavailable = [d for d in devices if d["state"] != "device"]

    if requested_serial:
        matched = [d for d in devices if d["serial"] == requested_serial]
        if not matched:
            print(f"Error: ADB device '{requested_serial}' was not found.")
            if devices:
                _print_adb_devices(devices, "Currently visible ADB devices:")
            else:
                print("No ADB devices detected.")
            sys.exit(1)
        if matched[0]["state"] != "device":
            print(f"Error: ADB device '{requested_serial}' is '{matched[0]['state']}', not ready.")
            sys.exit(1)
        return requested_serial

    if not ready:
        print("Error: no usable ADB device found.")
        if unavailable:
            _print_adb_devices(unavailable, "Detected ADB devices that are not ready:")
        else:
            print("Please connect a board and run: adb devices")
        sys.exit(1)

    if len(ready) == 1:
        if unavailable:
            _print_adb_devices(unavailable, "Ignoring ADB devices that are not ready:")
        return ready[0]["serial"]

    _print_adb_devices(ready, "Multiple ADB devices detected. Please specify which one to monitor:")
    if unavailable:
        _print_adb_devices(unavailable, "ADB devices that are not ready:")

    if not sys.stdin.isatty():
        print("Error: multiple ADB devices found. Re-run with -s <serial> to select one.")
        sys.exit(1)

    while True:
        try:
            choice = input("Select device index or serial: ").strip()
        except EOFError:
            print("Error: no device selected.")
            sys.exit(1)
        if not choice:
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(ready):
                return ready[idx - 1]["serial"]
        for dev in ready:
            if dev["serial"] == choice:
                return dev["serial"]
        print("Invalid selection, please try again.")

def wait_adb_device_ready(serial, timeout=ADB_ROOT_WAIT_SEC):
    """Wait until the selected ADB device is back online after adb root."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        for dev in list_adb_devices():
            if dev["serial"] == serial and dev["state"] == "device":
                p = subprocess.run(
                    ["adb", "-s", serial, "shell", "echo", "ok"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if p.returncode == 0 and b"ok" in (p.stdout or b""):
                    return True
        if ":" in serial:
            subprocess.run(
                ["adb", "connect", serial],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        time.sleep(0.5)
    return False

def ensure_adb_root(serial):
    """Restart adbd as root on the selected device and wait until it is ready."""
    print(f"Running adb -s {serial} root ...")
    p = subprocess.run(
        ["adb", "-s", serial, "root"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out = _decode_output(p.stdout)
    err = _decode_output(p.stderr)
    msg = " ".join(x for x in (out, err) if x)
    if msg:
        print(msg)

    lowered = msg.lower()
    if p.returncode != 0 or "cannot run as root" in lowered or "production builds" in lowered:
        print("Error: adb root failed. This tool needs a rooted adb session to read NPU debug nodes.")
        sys.exit(1)

    if not wait_adb_device_ready(serial):
        print(f"Error: ADB device '{serial}' did not come back online after adb root.")
        sys.exit(1)

    id_out = subprocess.run(
        ["adb", "-s", serial, "shell", "id"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    ident = _decode_output(id_out.stdout)
    if "uid=0" not in ident:
        print(f"Error: adb is not running as root on '{serial}'. Current id: {ident or 'unknown'}")
        sys.exit(1)

def prepare_adb(requested_serial=None):
    """Discover ADB devices, select one if needed, then run adb root."""
    global ADB_SERIAL
    serial = select_adb_serial(requested_serial or os.environ.get("ANDROID_SERIAL"))
    ADB_SERIAL = serial
    print(f"Using ADB device: {serial}")
    ensure_adb_root(serial)
    print(f"ADB root ready: {serial}")

def execute_shell(cmd: str):
    """Execute commands based on architecture: arm64 executes directly, x86 via adb."""
    if IS_ARM64:
        # arm64
        p = subprocess.run(
            cmd,
            shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    else:
        # Execute via ADB on x86, targeting the selected device
        p = run_adb(["shell", cmd])
    out = (p.stdout or b"").decode(errors="ignore").strip()
    err = (p.stderr or b"").decode(errors="ignore").strip()
    return p.returncode, out, err

def path_exists(path: str) -> bool:
    """Check whether the path exists based on the architecture."""
    if IS_ARM64:
        return os.path.exists(path)
    _, out, _ = execute_shell(f'[ -e "{path}" ] && echo YES || echo NO')
    return out.strip().endswith("YES")

def write_node(path: str, value) -> None:
    """Write a value to a sysfs/proc node, retrying with su if needed."""
    if IS_ARM64:
        try:
            with open(path, "w") as f:
                f.write(str(value))
            return
        except Exception:
            pass
    rc, _, err = execute_shell(f'echo {value} > "{path}"')
    if rc != 0 or "Permission denied" in err:
        execute_shell(f'su -c \'echo {value} > "{path}"\'')

def list_dir(path: str):
    """List directory entries on the target device."""
    if IS_ARM64:
        try:
            return os.listdir(path)
        except Exception:
            pass
    rc, out, _ = execute_shell(f'ls -1 "{path}"')
    if (rc != 0 or not out):
        rc, out, _ = execute_shell(f'ls "{path}"')
    if rc != 0 or not out:
        return []
    # Some shells print multiple entries on one line, so split on any whitespace.
    return [name.strip() for name in out.split() if name.strip()]

def get_adla_devices():
    """Discover ADLA instances under /sys/class/adla, e.g. adla0, adla1."""
    global _adla_devices_cache
    if _adla_devices_cache is not None:
        return _adla_devices_cache

    found = set()
    for name in list_dir(ADLA_SYSFS_ROOT):
        for token in re.findall(r"adla\d+", name):
            found.add(token)

    # Probe common instance names as a fallback when ls output is incomplete.
    if IS_ARM64:
        for i in range(16):
            name = f"adla{i}"
            if path_exists(f"{ADLA_SYSFS_ROOT}/{name}"):
                found.add(name)
    else:
        _, out, _ = execute_shell(
            'i=0; while [ $i -lt 16 ]; do '
            '[ -e /sys/class/adla/adla$i ] && echo adla$i; '
            'i=$((i+1)); done'
        )
        for token in re.findall(r"adla\d+", out or ""):
            found.add(token)

    devices = sorted(found, key=lambda n: int(n[4:]))
    if devices:
        _adla_devices_cache = devices
    return devices

def adla_device_node(dev: str, relpath: str) -> str:
    return f"{ADLA_SYSFS_ROOT}/{dev}/device/{relpath}"

def find_device_node(dev: str, candidates):
    """Return the first existing node path among candidate relative paths."""
    for relpath in candidates:
        path = adla_device_node(dev, relpath)
        if path_exists(path):
            return path
    return None

def get_utilization_nodes():
    """Return utilization node paths for every available ADLA device."""
    global _utilization_nodes_cache
    if _utilization_nodes_cache is not None:
        return _utilization_nodes_cache

    nodes = []
    for dev in get_adla_devices():
        path = find_device_node(dev, ("debug/utilization", "utilization"))
        if path:
            nodes.append(path)
    if not nodes and path_exists(SOC_C302):
        nodes = [SOC_C302]
    if nodes:
        _utilization_nodes_cache = nodes
    return nodes

def get_nn_loading_nodes():
    """Return nn_loading node paths for every available ADLA device."""
    global _nn_loading_nodes_cache
    if _nn_loading_nodes_cache is not None:
        return _nn_loading_nodes_cache

    nodes = []
    for dev in get_adla_devices():
        path = find_device_node(dev, ("debug/nn_loading", "nn_loading"))
        if path:
            nodes.append(path)
    if not nodes and path_exists(NN_LOADING_C302):
        nodes = [NN_LOADING_C302]
    if nodes:
        _nn_loading_nodes_cache = nodes
    return nodes

def is_android_or_yocto_device():
    return bool(get_utilization_nodes()) and get_utilization_nodes()[0] != SOC_C302

def enable_npu_utilization():
    for target in get_utilization_nodes():
        write_node(target, 1)

def enable_nn_loading():
    """Enable nn_loading recording on all ADLA devices."""
    for node in get_nn_loading_nodes():
        write_node(node, 1)

def disable_nn_loading():
    """Disable nn_loading recording on all ADLA devices."""
    for node in get_nn_loading_nodes():
        write_node(node, 0)

def _parse_nn_loading_output(out: str):
    """Parse nn_loading output into a percentage or a list of percentages."""
    if not out:
        return None
    out = out.strip()

    # first parse multiple values with NPU label: NPU0 50%, NPU1 60%
    matches = re.findall(r"NPU\s*(\d+)\s*[:=]?\s*(\d+)\s*%?", out, re.I)
    if matches:
        pairs = [(int(i), int(v)) for i, v in matches]
        pairs.sort(key=lambda x: x[0])
        return [max(0, min(100, v)) for _, v in pairs]

    # then fallback to single value: match "90 %" or "90%" or "90"
    m = re.search(r"(\d+)\s*%?", out)
    if not m:
        return None
    try:
        value = int(m.group(1))
        return max(0, min(100, value))
    except ValueError:
        return None

def get_nn_loading():
    """Get nn_loading percentage (0-100) for all ADLA devices.

    output format:
    - "72" / "72 %" / "72%"
    - "NPU0 50%, NPU1 60%" (multiple values output by one cat command)
    """
    nodes = get_nn_loading_nodes()
    if not nodes:
        return None

    values = []
    for node in nodes:
        _, out, err = _read_node(node)
        if err and "No such file" in err:
            continue
        parsed = _parse_nn_loading_output(out)
        if parsed is None:
            continue
        if isinstance(parsed, list):
            values.extend(parsed)
        else:
            values.append(parsed)

    if not values:
        return None
    # Keep scalar output for a single NPU so existing display stays unchanged.
    if len(values) == 1:
        return values[0]
    return values

def _read_node(path: str):
    if IS_ARM64:
        try:
            with open(path, "r") as f:
                return 0, f.read().strip(), ""
        except Exception as e:
            return 1, "", str(e)
    return execute_shell(f'cat "{path}"')

def _parse_utilization_output(out: str):
    """Parse utilization output into a list of percentages."""
    if not out:
        return [0]

    matches = re.findall(r"NPU\s*(\d+)\s*[:=]?\s*(-?\d+)\s*%?", out, re.I)
    if matches:
        pairs = [(int(i), int(v)) for i, v in matches]
        pairs.sort(key=lambda x: x[0])
        return [0 if v < 0 else max(0, min(100, v)) for _, v in pairs]

    m = re.search(r'(?:NPU\s*load|adla\s*utilization)?\s*:?\s*(-?\d+)\s*%', out, re.I)
    if not m:
        m = re.search(r'(-?\d+)', out)
    if m:
        v = int(m.group(1))
        return [0] if v < 0 else [max(0, min(100, v))]
    return [0]

def get_npu_utilization():
    nodes = get_utilization_nodes()
    if not nodes:
        return [0]

    readings = []
    need_enable = False
    for node in nodes:
        _, out, err = _read_node(node)
        readings.append((out, err))
        if out and 'please' in out.lower():
            need_enable = True

    if need_enable:
        enable_npu_utilization()
        readings = []
        for node in nodes:
            _, out, err = _read_node(node)
            readings.append((out, err))

    values = []
    for out, err in readings:
        if err and "No such file" in err:
            values.append(0)
            continue
        values.extend(_parse_utilization_output(out))

    return values if values else [0]

# get CPU loading
def read_cpu_times():
    """Read CPU time statistics, returning (idle_time, total_time) for each CPU."""
    if IS_ARM64:
        # arm64 directly reads local files
        with open('/proc/stat', 'r') as f:
            lines = f.read().splitlines()
    else:
        # Reading via ADB on x86
        result = run_adb(['shell', 'cat', '/proc/stat'])
        if result.returncode != 0:
            return []
        lines = result.stdout.decode().splitlines()

    cpu_stats = []
    for line in lines:
        parts = line.strip().split()
        if not parts or not parts[0].startswith("cpu"):
            continue
        
        # Skip the “cpu” total row and process only cpu0, cpu1, cpu2...
        if parts[0] == "cpu":
            continue
            
        # /proc/stat: cpu0 user nice system idle iowait irq softirq steal guest guest_nice
        # At least 5 fields are required.(user, nice, system, idle, iowait)
        if len(parts) < 5:
            continue
            
        try:
            values = list(map(int, parts[1:]))
            # idle is the 4th field (index 3), iowait is the 5th field (index 4)
            # If the field is missing, use the default value 0.
            #
            # Align with `top -h` expectation: treat `iowait` as "busy" instead
            # of folding it into idle time.
            idle = values[3] if len(values) > 3 else 0
            # iowait intentionally not added into idle_time.
            idle_time = idle
            total_time = sum(values)
            cpu_stats.append((idle_time, total_time))
        except (ValueError, IndexError):
            continue

    return cpu_stats

def get_cpu_usage():
    """Calculate CPU usage, utilizing a caching mechanism to avoid waiting each time and improve refresh speed."""
    global _cpu_stats_cache, _cpu_stats_cache_time
    
    current_time = time.time()
    cpu_stats1 = None
    
    # If the cache exists and more than 0.5 seconds have passed since the last sample, use the cache.
    if _cpu_stats_cache is not None and (current_time - _cpu_stats_cache_time) >= 0.5:
        cpu_stats1 = _cpu_stats_cache
    else:
        # First call or cache expiration requires resampling.
        cpu_stats1 = read_cpu_times()
        if not cpu_stats1:
            return []
        # Wait 0.5 seconds for the second sampling (balancing accuracy and response speed)
        time.sleep(0.5)
    
    cpu_stats2 = read_cpu_times()
    if not cpu_stats2 or len(cpu_stats2) != len(cpu_stats1):
        return []

    # Update Cache
    _cpu_stats_cache = cpu_stats2
    _cpu_stats_cache_time = time.time()

    usage = []
    for i in range(len(cpu_stats1)):
        idle1, total1 = cpu_stats1[i]
        idle2, total2 = cpu_stats2[i]
        
        idle_delta = idle2 - idle1
        total_delta = total2 - total1
        
        if total_delta <= 0:
            usage.append(0.0)
        else:
            # CPU usage = (1 - idle_time / total_time) * 100
            usage_percent = 100.0 * (1.0 - idle_delta / total_delta)
            # Limited to the range of 0-100%
            usage_percent = max(0.0, min(100.0, usage_percent))
            usage.append(round(usage_percent, 1))

    return usage

def get_npudriver_version():
    """Read one driver version. All ADLA instances share the same KMD version."""
    devices = get_adla_devices()
    version_nodes = []
    if devices:
        version_nodes = [adla_device_node(dev, "kmd_version") for dev in devices]
    version_nodes.append("/proc/mbp/adla_version")

    last_err = ""
    for version_node in version_nodes:
        if devices and version_node != "/proc/mbp/adla_version" and not path_exists(version_node):
            continue
        rc, out, err = _read_node(version_node)
        if rc != 0 or not out:
            last_err = err
            continue
        # Keep the full version string, including forms like 2.0.2.164_1.164.0
        match = re.search(r'ADLA\s*Version\s*:\s*(\S+)', out, re.I)
        if match:
            return match.group(1)
        token = out.strip().splitlines()[0].strip()
        if token:
            return token

    if last_err:
        return f"Failed to read version: {last_err}"
    return "unknown"

def get_memory_usage():
    """Obtain memory usage with a more accurate calculation method"""
    if IS_ARM64:
        # arm64 directly reads local files
        try:
            with open('/proc/meminfo', 'r') as f:
                mem_info = f.read()
        except Exception as e:
            return None
    else:
        # Reading via ADB on x86
        result = run_adb(['shell', 'cat', '/proc/meminfo'])
        if result.returncode != 0:
            return None
        mem_info = result.stdout.decode()

    mem_total = None
    mem_free = None
    mem_available = None
    buffers = None
    cached = None
    
    for line in mem_info.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
            
        key = parts[0].rstrip(':')
        value = int(parts[1])
        
        if key == "MemTotal":
            mem_total = value
        elif key == "MemFree":
            mem_free = value
        elif key == "MemAvailable":
            mem_available = value
        elif key == "Buffers":
            buffers = value
        elif key == "Cached":
            cached = value

    if mem_total is None or mem_total == 0:
        return None
    
    # Using the same calculation method as htop: MemTotal - MemFree - Buffers - Cached
    if mem_free is not None:
        # Calculate the actual memory used
        if buffers is not None and cached is not None:
            # Used Memory = Total Memory - Free Memory - Puffer - Cache
            mem_used = mem_total - mem_free - buffers - cached
        else:
            # If Buffers and Cached information are unavailable, use MemFree for calculation.
            mem_used = mem_total - mem_free
        
        # Calculate utilization rate
        memory_usage_percent = 100.0 * mem_used / mem_total
    elif mem_available is not None:
        # Alternative: If MemFree is unavailable, use MemAvailable.
        memory_usage_percent = 100.0 * (mem_total - mem_available) / mem_total
    else:
        return None
    
    # Limited to the range of 0-100%
    memory_usage_percent = max(0.0, min(100.0, memory_usage_percent))
    return round(memory_usage_percent, 1)

# update
def matplotShow(frame):
    # get NPU utilization
    npu_utilization = get_npu_utilization()
    for i, bar in enumerate(bar_npu):
        if npu_utilization[i] > 50:
            bar.set_color('red')
        else:
            bar.set_color('green')
        bar.set_height(npu_utilization[i])

    # get CPU loading
    cpu_load = get_cpu_usage()
    for i, bar in enumerate(bar_cpu):
        if cpu_load[i] > 50:
            bar.set_color('red')
        else:
            bar.set_color('green')
        bar.set_height(cpu_load[i])

    return bar_npu + bar_cpu

# display
def draw_bar(win, y, x, value, label, max_width=40):
    bar_length = int((value / 100) * max_width)
    color = 1 if value < 50 else 2
    win.addstr(y, x, label + ": " + f"{value}% | ".rjust(9))
    win.addstr(y, x + len(label) + 11, "|" * bar_length, curses.color_pair(color))
    win.addstr(y, x + len(label) + 11 + bar_length, " " * (max_width - bar_length))
    win.addstr(y, x + len(label) + 11 + max_width + 1, "|")

def draw_bar_vertical(win, flag, y, x, value, colorid, ch):
    if flag == 0 :
        for i in range(value):
            if colorid != 0 :
                win.addstr(y + i, x, ch, curses.color_pair(colorid))
            else :
                win.addstr(y + i, x, ch)
    elif flag == 1:
        for i in range(value):
            if colorid != 0 :
                win.addstr(y - i, x, ch, curses.color_pair(colorid))
            else :
                win.addstr(y - i, x, ch)

def draw_logo(stdscr):
    max_y, max_x = stdscr.getmaxyx()  # Get window size
    for i, line in enumerate(logo):
        line_len = len(line)
        # Calculate the starting position of each row to center it.
        start_x = (max_x - line_len) // 2
        stdscr.addstr(i, start_x, line)  # Center each line in the window

def draw_usage_bar(stdscr, y, x, label, value, width=40):
    # Handle None / non-numeric to avoid TypeError
    if value is None:
        value = 0.0
    try:
        value = float(value)
    except Exception:
        value = 0.0
    value = max(0.0, min(100.0, value))

    bar_len = int(value / 100.0 * width)
    bar_start = "["
    bar_end = f"] {value:>5.1f}%"
    empty_part = " " * (width - bar_len)

    # Color matching
    color_pair = curses.color_pair(1) if value <= 50 else curses.color_pair(2)

    stdscr.addstr(y, x, f"{label:<8} ")
    stdscr.addstr(y, x + 9, bar_start)
    stdscr.addstr(y, x + 10, "|" * bar_len, color_pair)  # colored bar
    stdscr.addstr(y, x + 10 + bar_len, empty_part + bar_end)

def terminalShow(stdscr):
    curses.curs_set(0)  # Do not display the cursor
    stdscr.nodelay(1)   # No input required
    stdscr.timeout(50)  # 50ms timeout, matching actual ADB sampling rate

    # Initialize color
    curses.start_color() 
    curses.init_pair(1, curses.COLOR_GREEN, curses.COLOR_BLACK)  # Load below 50% uses green
    curses.init_pair(2, curses.COLOR_RED, curses.COLOR_BLACK)    # Load exceeding 50% indicates red
    curses.init_pair(3, curses.COLOR_MAGENTA, curses.COLOR_BLACK)  

    # Enable nn_loading recording when starting
    enable_nn_loading()

    try:
        while True:
            height, width = stdscr.getmaxyx()

            npu_utilization = get_npu_utilization()
            cpu_load = get_cpu_usage()
            memory_usage_percent = get_memory_usage()
            nn_loading_percent = get_nn_loading()
            npu_driver_version = "AMLNPU Driver: v" + (get_npudriver_version() or "unknown")
            tool_version_line = f"AMLNPU Utilization Monitor v{__version__}"

            stdscr.clear()
            max_y, max_x = stdscr.getmaxyx()

            # === Draw logo ===
            logo_y = 1
            draw_logo(stdscr)
            logo_height = len(logo)

            # === Draw Driver Info ===
            stdscr.addstr(logo_height + logo_y, 0, "-" * max_x)
            stdscr.addstr(logo_height + logo_y + 1, max_x // 2 - len(tool_version_line) // 2, tool_version_line)
            stdscr.addstr(logo_height + logo_y + 2, max_x // 2 - len(npu_driver_version) // 2, npu_driver_version)
            stdscr.addstr(logo_height + logo_y + 3, 0, "-" * max_x)

            # === Draw NPU utilizations ===
            y = logo_height + logo_y + 5
            stdscr.addstr(y, 2, "[NPU Utilization]")
            y += 1
            for i, utilization in enumerate(npu_utilization):
                draw_usage_bar(stdscr, y, 4, f"NPU{i}", utilization)
                y += 1

            # === Draw NPU Loading ===
            y += 1
            stdscr.addstr(y, 2, "[NPU Loading]")
            y += 1
            if nn_loading_percent is None:
                stdscr.addstr(y, 4, "not supported by this driver")
                y += 1
            elif isinstance(nn_loading_percent, list):
                for i, v in enumerate(nn_loading_percent):
                    draw_usage_bar(stdscr, y, 4, f"NPU{i}", v)
                    y += 1
            else:
                draw_usage_bar(stdscr, y, 4, "NPU0", nn_loading_percent)
                y += 1

            # === Draw CPU Loads ===
            if cpu_load and len(cpu_load) > 0:
                y += 1
                stdscr.addstr(y, 2, "[CPU Loading]")
                y += 1
                for i, load in enumerate(cpu_load):
                    draw_usage_bar(stdscr, y, 4, f"CPU{i+1}", load)
                    y += 1

            # === Draw Memory Usage ===
            y += 1
            stdscr.addstr(y, 2, "[Memory Usage]")
            y += 1
            draw_usage_bar(stdscr, y, 4, "Memory", memory_usage_percent)

            # After all drawings are complete, add an exit prompt.
            exit_hint = "hold 'q' to exit"
            exit_y = y + 3  # Two rows from the bottom
            exit_x = (max_x - len(exit_hint)) // 2

            # Display a prompt at the specified location
            stdscr.addstr(exit_y, exit_x, exit_hint, curses.color_pair(3))

            # Refresh the screen
            stdscr.refresh()

            # Check if the ‘q’ key is pressed to exit - Detect before entering sleep mode to avoid missing the key press
            key = stdscr.getch()
            if key == ord('q') or key == ord('Q'):  # Supports case-sensitive search
                break

            time.sleep(0.05)   # 50ms sampling interval, matching the actual ADB communication speed
            
            # After sleep, perform another check to enhance responsiveness.
            key = stdscr.getch()
            if key == ord('q') or key == ord('Q'):
                break
    finally:
        # Disable nn_loading recording when exiting
        disable_nn_loading()

def textShow():
    """Text mode display, used when curses is unavailable"""
    print(f"AMLNPU Utilization Monitor v{__version__} (Text Mode)")
    print("=" * 50)
    print("Press Ctrl+C to exit\n")
    
    # Enable nn_loading recording when starting
    enable_nn_loading()
    
    try:
        while True:
            npu_utilization = get_npu_utilization()
            cpu_load = get_cpu_usage()
            memory_usage_percent = get_memory_usage()
            nn_loading_percent = get_nn_loading()
            npu_driver_version = get_npudriver_version()
            
            # Clear Screen (Using ANSI Escape Sequences)
            if os.name == "nt":
                os.system("cls")
            else:
                print("\033[2J\033[H", end="")
            
            # Display Logo
            for line in logo:
                print(line)
            print()
            
            # Display NPU Driver Version
            print("-" * 50)
            print(f"AMLNPU Driver: v{npu_driver_version}")
            print(f"AMLNPU Utilization Monitor v{__version__}")
            print("-" * 50)
            print()
            
            # Display NPU Utilization
            print("[NPU Utilization]")
            for i, utilization in enumerate(npu_utilization):
                bar = "|" * int(utilization / 2)  # Simplified Progress Bar
                print(f"NPU{i:>4}: [{bar:<50}] {utilization:>5.1f}%")
            print()
            
            # Display NPU Loading
            print("[NPU Loading]")
            if nn_loading_percent is None:
                print("NPU Loading: not supported by this driver")
                print()
            elif isinstance(nn_loading_percent, list):
                for i, v in enumerate(nn_loading_percent):
                    bar = "|" * int(v / 2)
                    print(f"NPU{i:>4}: [{bar:<50}] {float(v):>5.1f}%")
                print()
            else:
                bar = "|" * int(nn_loading_percent / 2)
                print(f"NPU   0: [{bar:<50}] {nn_loading_percent:>5.1f}%")
                print()
            
            # Display CPU load
            if cpu_load and len(cpu_load) > 0:
                print("[CPU Loading]")
                for i, load in enumerate(cpu_load):
                    bar = "|" * int(load / 2)
                    print(f"CPU{i+1:>4}: [{bar:<50}] {load:>5.1f}%")
                print()
            
            # Display memory usage
            print("[Memory Usage]")
            if memory_usage_percent is not None:
                bar = "|" * int(memory_usage_percent / 2)
                print(f"Memory : [{bar:<50}] {memory_usage_percent:>5.1f}%")
            else:
                print("Memory : [Failed to read memory info]")
            
            time.sleep(0.5)  # Refreshes every 0.5 seconds
            
    except KeyboardInterrupt:
        print("\n\nExiting...")

def parse_args():
    parser = argparse.ArgumentParser(description="AMLNPU Utilization Monitor")
    parser.add_argument(
        "-s", "--serial",
        help="ADB device serial to monitor. Required when multiple devices are connected.",
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    # Host PC monitoring uses ADB: select the target device first, then adb root.
    if not IS_ARM64:
        prepare_adb(args.serial)

    # Windows: default to text mode unless curses is available.
    if os.name == "nt":
        if curses is None:
            textShow()
        else:
            try:
                curses.wrapper(terminalShow)
            except Exception:
                textShow()
    else:
        # Verify that you are in a valid terminal environment.
        term = os.environ.get("TERM", "")
        is_tty = os.isatty(sys.stdout.fileno()) if hasattr(sys.stdout, "fileno") else False

        # If TERM is not set or is not a valid terminal, use text mode.
        if curses is None or not term or term == "unknown" or not is_tty:
            print("Warning: Terminal not detected, using text mode.")
            print("To use curses mode, ensure TERM environment variable is set correctly.")
            print()
            textShow()
        else:
            try:
                curses.wrapper(terminalShow)
            except Exception:
                print("Error initializing curses, falling back to text mode...")
                print()
                textShow()
