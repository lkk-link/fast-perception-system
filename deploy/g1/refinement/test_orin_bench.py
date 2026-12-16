"""CPU-only bench tests. No model, privileged command, tegrastats or native code."""
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

APP = Path(__file__).resolve().parents[1] / 'app'
sys.path.insert(0, str(APP))
import bench_onboard_orin as bench
import orin_guard as guard
import orin_preflight as pre
import orin_records as records
import orin_worker as worker


class Temporary(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=APP)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


def run_plan(suite='full'):
    return list(bench.plan(bench.parse(['--suite', suite, '--frames', '150', '--rolling-main-map'])))


def fake_worker(folder, spec):
    if spec['name'] == 'preflight':
        records.save(folder / 'summary.json', dict(errors=[], verified_v3=True))
    elif spec['name'] == 'idle':
        records.save(folder / 'summary.json', dict(duration_s=30., power_samples=298, power_w=4.))
    else:
        n = spec['frames'] or 140
        records.save(folder / 'worker.json', dict(frames=n, duration_s=spec['seconds'] or 14.))
        fixed = (records.fixed_schedule(spec['warmup'], n, spec['matched_high'])
                 if spec['mode'] == 'fixed_interval' else None)
        with (folder / 'frames.csv').open('a', newline='', encoding='utf-8') as stream:
            table = csv.DictWriter(stream, fieldnames=records.COLUMNS)
            for i in range(n):
                hd = i in fixed if fixed is not None else i % 5 == 0
                res = records.UNIFORM.get(spec['mode'], '480x640' if hd else spec['low_res'])
                flags = dict.fromkeys(records.STAGES, 1.)
                flags['blocks_2_20_ms'] = 4.
                probe = spec['probe_k300']
                table.writerow(dict(frame_idx=i, source_id=str(i), epoch_ns=100+i,
                        phase='warmup' if i < spec['warmup'] else 'measure',
                        selected_res=res, probed=int(spec['mode'] == 'map_certified'), probe_k300=int(probe),
                        actual_k=300 if probe else records.RES[res], evidence_weight=2 if res == '480x640' else 1,
                        wall_clock_ms=10, f_Orin=.4, evidence_pool_mib=668.1875, live_blocks=12,
                        evicted_blocks=0, cuda_allocated_mib=70, cuda_reserved_mib=90, cuda_peak_mib=80,
                        valid_iou=1, class_agreement=.98, probability_mae=.001, **flags))
        summary = records.summarize_csv(folder, spec)
        records.save(folder/'summary.json', dict(summary, power_w=9., power_samples=291))
    (folder/'tegrastats.log').write_text('123 measure GPU@50C GR3D_FREQ 99%@900 VDD_IN 9000mW/8000mW\n')
    records.status(folder, 'OK')


class Preflight(Temporary):
    def test_cli_and_environment_switch(self):
        with patch.dict(os.environ, G1_ROLLING_MAIN_MAP='0'):
            args = bench.parse([])
            self.assertFalse(args.rolling_main_map)
            self.assertEqual((args.suite, args.precision, args.low_res), ('preflight', 'profile', '320x416'))
            self.assertTrue(bench.parse(['--rolling-main-map']).rolling_main_map)
            self.assertTrue(list(bench.plan(bench.parse(['--suite', 'p2'])))[-1]['rolling'])
        with patch.dict(os.environ, G1_ROLLING_MAIN_MAP='1'):
            self.assertTrue(bench.parse(['--preflight']).rolling_main_map)
            self.assertFalse(bench.parse(['--no-rolling-main-map']).rolling_main_map)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.parse(['--temp-c', 'nan'])

    def test_required_metadata_and_protected_hashes(self):
        with patch.object(pre, 'command', return_value=dict(code=0, output='123', error='')), \
             patch.object(pre, 'memory', return_value={'available': 4000}):
            result = pre.environment(self.root)
        self.assertEqual(result['config_sha256'], pre.PROFILE_HASH)
        self.assertEqual(result['model_lock_sha256'], pre.LOCK_HASH)
        for key in ('commit', 'git_dirty', 'l4t', 'jetpack', 'tensorrt', 'nvpmodel', 'clocks',
                    'cuda_toolkit', 'disk', 'meminfo_mib'):
            self.assertIn(key, result)
        self.assertEqual(pre.verify_v3()['native_per_100'], 24)

    def test_preflight_rejects_weight_decay(self):
        from mc_amr import MCAMR
        choose = MCAMR.choose
        def decay(plan):
            hw = choose(plan)
            if plan.lows:
                plan.weight = .4 * .6 ** (plan.lows-1)
            return hw
        with patch.object(MCAMR, 'choose', decay), self.assertRaisesRegex(ValueError, 'decay'):
            pre.verify_v3()

    def test_arch_check(self):
        with self.assertRaisesRegex(ValueError, '120'):
            pre.architectures('ELF file 1: test.sm_120.cubin')
        self.assertEqual(pre.architectures('sm_87 compute_87'), ['87'])
        self.assertEqual(pre.architectures('sm_87 sm_120'), ['120', '87'])
        so = self.root / 'bad.so'
        so.write_bytes(b'\x7fELF' + bytes(14) + b'\x3e\x00')
        with self.assertRaisesRegex(ValueError, 'AArch64'):
            pre.inspect_library(so)

    def test_low_memory_skip(self):
        spec = run_plan()[1]
        folder = self.root / 'smoke'
        records.prepare(folder, spec)
        with patch.object(bench, 'memory', return_value=dict(available=3071)), \
                patch.object(bench, 'supervise') as supervise:
            bench.group(folder, spec)
            supervise.assert_not_called()
        status = records.load(folder/'status.json')
        self.assertEqual(status['status'], 'SKIP')
        self.assertIn('MemAvailable', status['reason'])


class Watchdog(Temporary):
    def test_supervisor_interrupt_waits_for_cleanup(self):
        process = Mock()
        process.join.side_effect = [KeyboardInterrupt(), None]
        with patch.object(bench.multiprocessing, 'get_context') as ctx:
            ctx.return_value.Process.return_value = process
            with self.assertRaises(KeyboardInterrupt):
                bench.execute(self.root, {})
        process.terminate.assert_called_once()
        self.assertEqual(process.join.call_count, 2)
        with self.assertRaisesRegex(KeyboardInterrupt, 'stop signal'):
            bench.interrupted(15, None)

    def test_memory_temperature_and_power_formats(self):
        info = guard.memory('MemAvailable: 4194304 kB\nMemTotal: 16777216 kB\nSwapTotal: 1024 kB\nSwapFree: 0 kB')
        self.assertEqual(info, dict(available=4096., used=12288., total=16384., swap=1.))
        line = 'RAM 1 GR3D_FREQ 90%@[930,900] cpu@62C gpu@56.5C tj@62.5C VDD_IN 10200mW/9900mW'
        self.assertEqual(guard.tegra_values(line), dict(temp=62.5, mhz=900, watts=10.2))
        line = 'GR3D_FREQ 80%@720 GPU@82C POM_5V_IN 9500/9900'
        self.assertEqual(guard.tegra_values(line), dict(temp=82., mhz=720, watts=9.5))
        self.assertEqual(guard.new_lines(['OOM', 'ok'], ['ok', 'next']), ['next'])

    def test_red_lines_and_recovery(self):
        def sample(now=0, **kw):
            args = dict(mem=dict(used=14336., swap=522.), temp=94.9, mhz=1000, pool=700., lines=[])
            return g.sample(now, **(args | kw))
        g = guard.Guard(swap=10, temperature=95.)
        self.assertIsNone(sample())
        for key, args in [('system used', dict(mem=dict(used=14337., swap=10))),
                          ('swap', dict(mem=dict(used=1024., swap=523.))),
                          ('temperature', dict(temp=95.)),
                          ('evidence_pool', dict(pool=700.01))]:
            self.assertIn(key, sample(**args))
        for text in ('oom-kill: x', 'NVRM: Xid', 'CUDA out of memory', 'Killed process 10023', 'OOM'):
            self.assertIn(text, sample(lines=[text]))
        self.assertIsNone(sample(1, mhz=799))
        self.assertIsNone(sample(30, mhz=799))
        self.assertIsNone(sample(31, mhz=800))
        self.assertIsNone(sample(32, mhz=799))
        self.assertIsNone(sample(61.99, mhz=799))
        self.assertIn('GR3D', sample(62, mhz=799))

    def test_kill_group_and_reap_after_timeout(self):
        process = Mock(pid=987)
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired('mock', 2), 0]
        with patch.object(guard.os, 'killpg', create=True) as kill, \
             patch.object(signal, 'SIGKILL', 9, create=True):
            guard.stop(process)
        self.assertEqual([a.args for a in kill.call_args_list], [(987, signal.SIGTERM), (987, 9)])
        self.assertEqual(process.wait.call_count, 2)

    def test_running_group_abort_saves_reason_and_stops_both(self):
        spec = run_plan()[1]
        folder = self.root/'smoke'
        records.prepare(folder, spec)
        mem = dict(used=2048, available=8192, swap=0)
        tg, process = Mock(), Mock()
        tg.poll.return_value = process.poll.return_value = None
        telemetry = Mock(latest=True)
        telemetry.read.side_effect = [('startup', 55, 900), ('measure', 95, 900)]
        with patch.object(bench, 'memory', return_value=mem), patch.object(guard, 'memory', return_value=mem), \
             patch.object(guard, 'Telemetry', return_value=telemetry), \
             patch.object(guard, 'kernel_tail', return_value=['ok']), \
             patch.object(guard.subprocess, 'Popen', side_effect=[tg, process]) as popen, \
             patch.object(guard, 'stop') as stop:
            bench.group(folder, spec)
        self.assertEqual(popen.call_count, 2)
        self.assertEqual([c.args[0] for c in stop.call_args_list], [process, tg])
        info = records.load(folder / 'status.json')
        self.assertEqual(info['status'], 'ABORT')
        self.assertIn('temperature 95', info['reason'])

    def test_telemetry_timestamp_phases_and_energy(self):
        folder = self.root
        records.mark(folder, 'measure')
        telemetry = guard.Telemetry(folder)
        with patch.object(guard.time, 'time_ns', side_effect=[1_000_000_000, 1_100_000_000]):
            telemetry.collect(NS(stdout=iter(['GPU@40C GR3D_FREQ 95%@900 VDD_IN 8W/8W',
                                              'GPU@50C GR3D_FREQ 80%@720 VDD_IN 10W/9W'])))
        self.assertEqual(telemetry.read(), ('measure', 50., 720))
        self.assertIn('1000000000 measure', (folder/'tegrastats.log').read_text())
        report = telemetry.report(4., 2)
        self.assertAlmostEqual(report['energy_j'], .9)
        self.assertAlmostEqual(report['net_j_per_frame'], .25)


class Measurements(Temporary):
    def test_p0_matched_budget_and_p1_order(self):
        groups = run_plan()
        self.assertEqual([g['name'] for g in groups], [
            'preflight', 'smoke', 'idle', 'p0_dense_480', 'p0_uniform_384', 'p0_uniform_320',
            'p0_map_certified', 'p0_fixed_interval', 'p1_k300_uniform_384', 'p1_k300_dense_480', 'p2_rolling'])
        self.assertEqual(groups[-1]['seconds'], 600)
        chosen = records.fixed_schedule(30, 180, (8, 36))
        self.assertEqual(sum(i < 30 for i in chosen), 8)
        self.assertEqual(len(chosen), 44)
        gaps = np.diff(sorted(i for i in chosen if i >= 30))
        self.assertTrue(set(gaps) <= {4, 5})
        self.assertIn('escalation', bench.skip_reason(groups[9], {groups[8]['name']: dict(status='ABORT')}))
        self.assertIn('escalation', bench.skip_reason(groups[10], {groups[9]['name']: dict(status='ABORT')}))

    def test_smoke_gates(self):
        valid = np.ones((2, 2), bool)
        prob = np.array([valid, ~valid], np.float32)
        self.assertEqual(worker.smoke_metrics((prob, valid), (prob, valid))['class_agreement'], 1.)
        for p, v in ((prob[::-1], valid), (prob, ~valid), (prob * np.nan, valid), (prob*.9, valid)):
            with self.assertRaises(ValueError):
                worker.smoke_metrics((prob, valid), (p, v))

    def test_packet_stream_and_p2_monotonic_replay(self):
        for i in range(2):
            np.savez(self.root / f'{i:06d}.npz', frame_id=str(i), timestamp_ns=i+1,
                     rgb=np.zeros((480, 640, 3), np.uint8), rgb_valid=np.ones((480, 640), bool),
                     depth_m=np.ones((480, 640), np.float32), T_map_camera=np.eye(4), K=np.eye(3))
        with contextlib.closing(worker.frames(self.root, True)) as source:
            frames = [next(source) for _ in range(5)]
        self.assertEqual(len(set(f.frame_id for f in frames)), 5)
        self.assertTrue(all(a.timestamp_ns < b.timestamp_ns for a, b in zip(frames, frames[1:])))

    def test_csv_detects_broken_stage_and_pool(self):
        spec = run_plan()[3]
        folder = self.root / spec['name']
        records.prepare(folder, spec)
        fake_worker(folder, spec)
        records.validate(folder)
        summary = records.load(folder / 'summary.json')
        self.assertEqual((summary['measured'], summary['f_Orin']), (120, .4))
        csv_file = folder / 'frames.csv'
        original = csv_file.read_text()
        for updated in (original.replace('668.1875', '701'), original.replace(',4.0,', ',nan,'),
                        '\n'.join(original.splitlines()[:-1])):
            csv_file.write_text(updated)
            with self.assertRaises(ValueError):
                records.validate(folder)

    def suite(self, runner):
        host = dict(commit='abc', git_dirty=False, config_sha256='profile', model_lock_sha256='lock')
        with patch.object(bench, 'environment', return_value=host), \
                patch.object(bench, 'execute', side_effect=runner), contextlib.redirect_stdout(io.StringIO()):
            result = bench.main(['--suite', 'full', '--rolling-main-map', '--results', str(self.root)])
        return result, next(p for p in self.root.iterdir() if p.is_dir())

    def test_full_archive_and_checksums(self):
        code, root = self.suite(fake_worker)
        self.assertEqual(code, 0)
        self.assertEqual(records.load(root / 'p0_fixed_interval/manifest.json')['matched_high'], [6, 30])
        archive = self.root / (root.name+'.tar.gz')
        self.assertEqual(Path(str(archive)+'.sha256').read_text().split()[0],
                         hashlib.sha256(archive.read_bytes()).hexdigest())
        with tarfile.open(archive, 'r:gz') as tar:
            contents = tar.extractfile(root.name+'/SHA256SUMS').read().decode().splitlines()
            for row in contents:
                digest, relative = row.split('  ', 1)
                self.assertEqual(digest, hashlib.sha256(tar.extractfile(root.name+'/'+relative).read()).hexdigest())
        self.assertTrue(records.load(root / 'suite.json')['passed'])

    def test_smoke_failure_retained_no_retry(self):
        launched = []
        def runner(folder, spec):
            launched.append(folder.name)
            if folder.name == 'smoke':
                raise ValueError('Non-finite FP16')
            fake_worker(folder, spec)
        code, root = self.suite(runner)
        self.assertEqual(code, 1)
        self.assertEqual(launched, ['preflight', 'smoke'])
        self.assertEqual(records.load(root / 'smoke/status.json')['status'], 'ABORT')
        self.assertEqual(records.load(root / 'p2_rolling/status.json')['status'], 'SKIP')
        self.assertTrue((self.root / (root.name + '.tar.gz')).exists())


if __name__ == '__main__':
    unittest.main()
