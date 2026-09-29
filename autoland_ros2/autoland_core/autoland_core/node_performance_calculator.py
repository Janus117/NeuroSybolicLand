#!/usr/bin/env python3
"""
node_performance_calculator.py

Simple CLI utility to sample process performance metrics for processes matching
one or more name patterns and write results to CSV.

Features:
- Accepts multiple patterns (matched against full command line)
- Samples %CPU and %MEM multiple times and averages
- Records RSS and VMS (bytes) and elapsed time
- Tries to use psutil if available; falls back to 'ps' if not

Usage:
    python node_performance_calculator.py pattern1 [pattern2 ...] [-o out.csv] [-n samples] [-d delay]

Example:
    python node_performance_calculator.py simulation_launcher offboard_control -o perf.csv -n 3 -d 1

"""

import argparse
import csv
import datetime
import shutil
import subprocess
import sys
import time
import threading
try:
    import psutil
    HAS_PSUTIL = True
except Exception:
    HAS_PSUTIL = False


def find_pids_for_pattern(pattern:str)->list[int]:
    """Return list of PIDs whose cmdline contains the pattern."""
    pids = []
    if HAS_PSUTIL:
        for proc in psutil.process_iter(['pid', 'cmdline']):
            try:
                cmd = ' '.join(proc.info.get('cmdline') or [])
                if pattern in cmd:
                    pids.append(proc.info['pid'])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    else:
        # fallback to pgrep -f
        try:
            out = subprocess.check_output(['pgrep', '-f', pattern], text=True)
            for line in out.splitlines():
                line = line.strip()
                if line:
                    pids.append(int(line))
        except subprocess.CalledProcessError:
            # no matches
            pass
    pid_set = sorted(set(pids))
    print(f"found {len(pid_set)} processes with pattern {pattern}")
    return pid_set


def sample_pid(pid:int, samples:int=3, delay:float=1.0)->dict[str,int|float|str]:
    """Sample CPU and memory for a single PID and return aggregated info.

    Returns dict with keys: pid, cmdline, avg_cpu, avg_mem, rss, vms, etime
    """
    # If psutil available, use it
    if HAS_PSUTIL:
        try:
            p = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return None

        # Ensure we have a cmdline string
        try:
            cmd = ' '.join(p.cmdline()) or p.name()
        except Exception:
            cmd = str(p.pid)

        cpu_acc = 0.0
        mem_acc = 0.0
        samples_collected = 0

        # psutil's per-process cpu_percent with interval is blocking and measures over interval
        for i in range(samples):
            try:
                cpu = p.cpu_percent(interval=delay)
                mem = p.memory_percent()
            except (psutil.NoSuchProcess, psutil.AccessDenied) as e:
                print(f"failed to obtain cpu and memory values: {e}")
                break
            cpu_acc += cpu
            mem_acc += mem
            samples_collected += 1

        if samples_collected == 0:
            print("failed to obtain samples")

        avg_cpu = cpu_acc / samples_collected
        avg_mem = mem_acc / samples_collected

        try:
            mem_info = p.memory_info()
            rss = mem_info.rss
            vms = mem_info.vms
        except Exception:
            rss = 0
            vms = 0

        try:
            # elapsed time since process start
            etime_seconds = time.time() - p.create_time()
            # format as H:M:S
            etime = str(datetime.timedelta(seconds=int(etime_seconds)))
        except Exception:
            etime = ''

        return {
            'pid': pid,
            'cmdline': cmd,
            'avg_cpu': f"{avg_cpu:.3f}",
            'avg_mem': f"{avg_mem:.3f}",
            'rss': str(rss),
            'vms': str(vms),
            'etime': etime,
        }
    else:
        # fallback: use ps in a loop
        cpu_acc = 0.0
        mem_acc = 0.0
        samples_collected = 0
        cmdline = ''
        rss = '0'
        vms = '0'
        etime = ''
        for i in range(samples):
            try:
                out = subprocess.check_output(['ps', '-p', str(pid), '-o', 'pcpu=', '-o', 'pmem=', '-o', 'rss=', '-o', 'vsize=', '-o', 'etime=', '-o', 'args='], text=True)
                if not out:
                    break
                parts = out.strip().split()
                # pcpu pmem rss vsize etime args...
                if len(parts) < 6:
                    break
                cpu = float(parts[0])
                mem = float(parts[1])
                rss = parts[2]
                vms = parts[3]
                etime = parts[4]
                # cmdline is rest
                cmdline = ' '.join(parts[5:])
                cpu_acc += cpu
                mem_acc += mem
                samples_collected += 1
            except subprocess.CalledProcessError:
                break
            time.sleep(delay)

        if samples_collected == 0:
            return None

        avg_cpu = cpu_acc / samples_collected
        avg_mem = mem_acc / samples_collected
        return {
            'pid': pid,
            'cmdline': cmdline,
            'avg_cpu': f"{avg_cpu:.3f}",
            'avg_mem': f"{avg_mem:.3f}",
            'rss': rss,
            'vms': vms,
            'etime': etime,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description='Sample performance of processes matching given patterns')
    parser.add_argument('-p','--patterns', nargs='+', help='One or more patterns to match against the process cmdline',required=True)
    parser.add_argument('-o', '--output', default='node_performance.csv', help='CSV output file')
    parser.add_argument('-n', '--samples', type=int, default=3, help='Number of samples to average (default 3)')
    parser.add_argument('-d', '--delay', type=float, default=1.0, help='Delay between samples in seconds (default 1)')
    parser.add_argument('-s','--sets',type=int,default=1,help='number of times to poll each pid.')
    parser.add_argument('-t','--threads',type=int,default=4,help='maximum concurrent sampling threads')
    args = parser.parse_args(argv)

    out_file:str = args.output
    samples:int = args.samples
    delay:float = args.delay
    sets:int = args.sets

    # Ensure psutil availability note
    if not HAS_PSUTIL:
        print('psutil not available, falling back to ps and pgrep. Install psutil for better accuracy (pip install psutil)\n')
    else:
        print("Found psutils, using it for improved accuracy rather than calling pgrep python subfunctions\n")
    # Prepare CSV header if file doesn't exist
    header:list[str] = ['timestamp', 'pattern', 'pid', 'cmdline', 'avg_cpu_pct', 'avg_mem_pct', 'rss_bytes', 'vms_bytes', 'etime']
    write_header:bool = False
    try:
        with open(out_file, 'r'):
            pass
    except FileNotFoundError:
        write_header = True

    with open(out_file, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        if write_header:
            writer.writerow(header)
        for _ in range(sets):
            # Build a list of tasks (pattern, pid)
            tasks = []
            for pattern in args.patterns:
                pids = find_pids_for_pattern(pattern)
                if not pids:
                    print(f'No processes found for pattern: {pattern}', file=sys.stderr)
                    continue
                for pid in pids:
                    tasks.append((pattern, pid))

            if not tasks:
                print('No processes to sample in this set.', file=sys.stderr)
                writer.writerow([])
                continue

            # Concurrency controls
            sem = threading.BoundedSemaphore(args.threads if args.threads > 0 else 1)
            lock = threading.Lock()

            def worker(pattern, pid):
                with sem:
                    print(f'Sampling PID {pid} for pattern "{pattern}" (samples={samples}, delay={delay})')
                    info = sample_pid(pid=pid, samples=samples, delay=delay)
                    if not info:
                        print(f'PID {pid} vanished or inaccessible during sampling', file=sys.stderr)
                        return
                    timestamp = datetime.datetime.now().isoformat()
                    with lock:
                        writer.writerow([timestamp, pattern, info['pid'], info['cmdline'], info['avg_cpu'], info['avg_mem'], info['rss'], info['vms'], info['etime']])
                        csvfile.flush()
                    

            # Start threads
            threads = []
            pids = []
            for pattern, pid in tasks:
                t = threading.Thread(target=worker, args=(pattern, pid))
                t.start()
                threads.append(t)
                pids.append(pid)
            
            # Wait for all workers to finish
            for t in threads:
                t.join()

            # Separator between sets
            print(f'Wrote metrics for PIDs {pids} -> {out_file}')
            writer.writerow([])

if __name__ == '__main__':
    main()
