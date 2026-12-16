"""Independent 1 Hz Jetson watchdog. Never import torch here."""
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import subprocess
import sys
import threading
import time

from orin_records import APP, load, mark, save, summarize_csv

MIN_AVAILABLE = 3*1024
MAX_USED = 14*1024
MAX_SWAP_DELTA = 512
MAX_POOL = 700
ERROR = re.compile(r'\b(?:oom(?:[-_ ](?:kill|killer|reaper))?|nvrm)\b|out of memory|killed process \d+', re.I)
TEMP = re.compile(r'@(-?\d+(?:\.\d+)?)C\b')
GPU = re.compile(r'GR3D(?:_FREQ)?\s+\d+%\s*@\s*\[?(\d+(?:,\s*\d+)*)')
POWER = re.compile(r'\b(?:VDD_IN|POM_5V_IN|VIN_SYS_5V0)\s+(\d+(?:\.\d+)?)\s*(m?W)?(?:/|\s|$)')


class InsufficientMemory(RuntimeError):
    """Admission failed before launching a CUDA worker."""


def memory(text=None):
    if text is None:
        text = Path('/proc/meminfo').read_text()
    values = {k: int(v)/1024 for k, v in re.findall(r'^(\w+):\s+(\d+)\s+kB', text, re.M)}
    return dict(available=values['MemAvailable'], used=values['MemTotal'] - values['MemAvailable'],
                total=values['MemTotal'], swap=values['SwapTotal'] - values['SwapFree'])


def tegra_values(line):
    temps = [float(t) for t in TEMP.findall(line) if float(t) > -100]
    gpu = GPU.search(line)
    power = POWER.search(line)
    return dict(temp=max(temps, default=None),
                mhz=min(map(int, gpu[1].split(','))) if gpu else None,
                watts=float(power[1]) / (1 if power[2] == 'W' else 1000) if power else None)


def kernel_tail():
    result = subprocess.run(['dmesg', '--color=never'], text=True, errors='replace',
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2)
    if result.returncode:
        raise RuntimeError('dmesg unavailable: ' + result.stderr.strip())
    return result.stdout.splitlines()


def new_lines(before, after):
    for i in range(len(after)-1, -1, -1):
        if before and after[i] == before[-1]:
            return after[i+1:]
    return after


class Guard:
    def __init__(self, swap, temperature):
        self.swap, self.temperature = swap, temperature
        self.peak = 0
        self.drop_since = None

    def sample(self, now, mem, temp, mhz, pool, lines, measuring=True):
        for line in lines:
            if ERROR.search(line):
                return 'kernel/worker: ' + line.strip()[-500:]
        if mem['used'] > MAX_USED:
            return f"system used {mem['used']:.3f} MiB > {MAX_USED} MiB"
        if mem['swap'] - self.swap > MAX_SWAP_DELTA:
            return f"swap grew {mem['swap'] - self.swap:.3f} MiB > {MAX_SWAP_DELTA} MiB"
        if temp >= self.temperature:
            return f'temperature {temp} C >= {self.temperature} C'
        if not math.isfinite(pool) or pool > MAX_POOL:
            return f'evidence_pool_mib={pool} exceeds {MAX_POOL} MiB or is nonfinite'
        if not measuring:
            self.drop_since = None
            return
        self.peak = max(self.peak, mhz)
        if mhz < .8 * self.peak:
            if self.drop_since is None:
                self.drop_since = now
            if now - self.drop_since >= 30:
                return f'GR3D {mhz} MHz below 80% of {self.peak} MHz for >=30s'
        else:
            self.drop_since = None


def stop(process):
    """Only the suite's own new session. Reap before the next group."""
    if process is None:
        return
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2.)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Telemetry:
    def __init__(self, folder):
        self.folder = folder
        self.lock = threading.Lock()
        self.latest = self.error = None
        self.temperature = -math.inf
        self.max_temp = -math.inf
        self.samples = 0
        self.watt_sum = 0.
        self.last_power = None
        self.joules = 0.
        self.start_epoch = None
        self.end_epoch = None
        self.freq_path = next(iter(Path('/sys/class/devfreq').glob('*gpu*/cur_freq')), None)

    def collect(self, process):
        try:
            with (self.folder / 'tegrastats.log').open('a', encoding='utf-8', buffering=1) as log:
                for line in process.stdout:
                    epoch = time.time_ns()
                    marker = load(self.folder / 'phase.json')
                    phase = marker['phase']
                    log.write(f'{epoch} {phase} {line.rstrip()}\n')
                    data = tegra_values(line)
                    if data['mhz'] is None and self.freq_path:
                        data['mhz'] = int(self.freq_path.read_text())/1e6
                    if data['temp'] is None or data['mhz'] is None:
                        continue
                    with self.lock:
                        self.latest = (time.monotonic(), phase, data)
                        self.temperature = max(self.temperature, data['temp'])
                        self.max_temp = max(self.max_temp, data['temp'])
                        watts = data['watts']
                        if phase in ('idle', 'measure') and watts is not None:
                            if self.samples:
                                self.joules += (self.last_power + watts)*.5*(epoch-self.end_epoch)/1e9
                            else:
                                self.start_epoch = epoch
                            self.last_power, self.end_epoch = watts, epoch
                            self.samples += 1
                            self.watt_sum += watts
        except Exception as exc:
            self.error = str(exc)

    def read(self):
        with self.lock:
            if self.error or not self.latest or time.monotonic() - self.latest[0] > 2.:
                raise RuntimeError('Missing/stale tegrastats temperature or GR3D: ' + str(self.error))
            _, phase, data = self.latest
            temp = max(self.temperature, data['temp'])
            self.temperature = -math.inf
            return phase, temp, data['mhz']

    def report(self, idle_watts, measured):
        if not self.samples or self.watt_sum <= 0:
            raise RuntimeError('No positive input power samples during measurement')
        duration = (self.end_epoch - self.start_epoch)/1e9
        result = dict(power_samples=self.samples, power_w=self.watt_sum/self.samples,
                      power_span_s=duration, energy_j=self.joules, max_temp_c=self.max_temp)
        if measured and idle_watts is not None:
            result.update(idle_w=idle_watts, net_j_per_frame=(self.joules - idle_watts*duration)/measured)
        return result


def supervise(folder, spec, initial):
    """Run inside a dedicated watchdog process, separate from CUDA and its allocator."""
    idle = spec['name'] == 'idle'
    guard = Guard(initial['swap'], spec['temp_c'])
    telemetry = Telemetry(folder)
    before = kernel_tail()
    tegra = worker = reader = None
    start = time.monotonic()
    peak_used = peak_swap = peak_pool = 0.
    with (folder / 'stderr.log').open('a', encoding='utf-8') as err, \
         (folder / 'stderr.log').open('r', encoding='utf-8', errors='replace') as scan, \
         (folder / 'watchdog.jsonl').open('a', encoding='utf-8', buffering=1) as samples, \
         (folder / 'stdout.log').open('a', encoding='utf-8') as out:
        try:
            command = ['tegrastats', '--interval', '100']
            if shutil.which('stdbuf'):
                command = ['stdbuf', '-oL', *command]
            tegra = subprocess.Popen(command, stdout=subprocess.PIPE,
                                     stderr=err, text=True, errors='replace', start_new_session=True)
            reader = threading.Thread(target=telemetry.collect, args=(tegra,), daemon=True)
            reader.start()
            while not telemetry.latest and tegra.poll() is None and time.monotonic()-start < 3.:
                time.sleep(.05)
            tick = time.monotonic()
            while True:
                if tegra.poll() is not None:
                    raise RuntimeError(f'tegrastats exited {tegra.returncode}')
                phase, temp, mhz = telemetry.read()
                current = kernel_tail()
                lines = new_lines(before, current) + scan.readlines()
                before = current
                mem = memory()
                if worker is None and phase == 'startup' and mem['available'] < MIN_AVAILABLE:
                    raise InsufficientMemory(f"MemAvailable={mem['available']:.3f} MiB < {MIN_AVAILABLE} MiB")
                path = folder / 'pool.json'
                pool = float(load(path)['evidence_pool_mib']) if path.exists() else 0.
                peak_used = max(peak_used, mem['used'])
                peak_swap = max(peak_swap, mem['swap']-initial['swap'])
                peak_pool = max(peak_pool, pool)
                now = time.monotonic()
                reason = guard.sample(now, mem, temp, mhz, pool, lines,
                                      phase in ('canvas_warmup', 'warmup', 'measure'))
                samples.write(json.dumps(dict(epoch_ns=time.time_ns(), phase=phase, temp_c=temp,
                    gr3d_mhz=mhz, pool_mib=pool, reason=reason, **mem)) + '\n')
                if reason:
                    raise RuntimeError(reason)
                if idle:
                    if phase == 'startup':
                        mark(folder, 'idle')
                        start = now
                    elif now - start >= 30.:
                        break
                elif worker is None:
                    worker = subprocess.Popen([sys.executable, '-B', '-u', str(APP/'orin_worker.py'), str(folder)],
                        stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True)
                    worker.stdin.write(b'supervised\n')
                    worker.stdin.close()
                elif worker.poll() is not None:
                    if worker.returncode:
                        message = (folder / 'stderr.log').read_text(encoding='utf-8', errors='replace').strip()
                        raise RuntimeError(f'worker exit {worker.returncode}: {message[-500:]}')
                    break
                elif now-start > max(1800., spec['seconds']+900.):
                    raise TimeoutError('Worker deadline exceeded')
                tick += 1.
                delay = max(0., tick-time.monotonic())
                if worker is not None:
                    try:
                        worker.wait(timeout=delay)
                    except subprocess.TimeoutExpired:
                        pass
                else:
                    time.sleep(delay)
            duration = time.monotonic()-start
        finally:
            try:
                stop(worker)
            finally:
                stop(tegra)
            if reader:
                reader.join(timeout=2.)
            if tegra:
                tegra.stdout.close()
            try:
                before = kernel_tail()
            finally:
                (folder / 'dmesg_tail.log').write_text('\n'.join(before[-300:])+'\n', encoding='utf-8')
    summary = dict(duration_s=duration, measured=0) if idle else summarize_csv(folder, spec)
    summary.update(telemetry.report(spec.get('idle_w'), summary['measured']),
                   peak_used_mib=peak_used, peak_swap_growth_mib=peak_swap, peak_pool_mib=peak_pool,
                   peak_gr3d_mhz=guard.peak)
    save(folder / 'summary.json', summary)
