$ErrorActionPreference = 'Stop'
$root = 'C:\LENAMTIEN\research\Computational AI foundation\neural-extrapolate'
Set-Location $root
$env:OMP_NUM_THREADS = '8'
$env:MKL_NUM_THREADS = '8'
$env:CUDA_VISIBLE_DEVICES = '-1'
$python = 'C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe'
$launch = Join-Path $root 'results/phase1a/recovery_preparation/launch/r003'
New-Item -ItemType Directory -Force -Path $launch | Out-Null
$stdout = Join-Path $launch 'stdout.log'
$stderr = Join-Path $launch 'stderr.log'
$meta = Join-Path $launch 'command_run.json'
$code = 'import subprocess, sys; sys.exit(subprocess.run([sys.executable, *sys.argv[1:]], timeout=1800).returncode)'
$argString = '-c "' + $code + '" experiments/phase1a/run_training.py --config "configs/phase1a/proposed_protocol_v0.5.0.json" --stage main --seed 44 --device cpu --dataset "data/phase1a/v0.4.1-d1-train-view" --output "results/phase1a/recovery-r003" --authorization "authorization/phase1a_recovery_r003.json"'
$started = (Get-Date).ToUniversalTime()
$p = Start-Process -FilePath $python -ArgumentList $argString -NoNewWindow -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
$p.EnableRaisingEvents = $true
$peak = [int64]0
$trainerPid = $null
while (-not $p.WaitForExit(500)) {
    if ($null -eq $trainerPid) {
        $child = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.ParentProcessId -eq $p.Id } | Select-Object -First 1
        if ($child) { $trainerPid = [int]$child.ProcessId }
    }
    if ($null -ne $trainerPid) {
        try { $proc = Get-Process -Id $trainerPid -ErrorAction Stop; if ($proc.PeakWorkingSet64 -gt $peak) { $peak = [int64]$proc.PeakWorkingSet64 } } catch { }
    }
}
$p.WaitForExit()
$exit = $p.ExitCode
$ended = (Get-Date).ToUniversalTime()
$payload = [ordered]@{
    experiment = 'R003'
    seed = 44
    task_name = 'NeuralExtrapolate-R003-recovery-20261201'
    launcher = 'native_scheduler_wrapper'
    supervisor_command = @($python, '-c', $code, 'experiments/phase1a/run_training.py', '--config', 'configs/phase1a/proposed_protocol_v0.5.0.json', '--stage', 'main', '--seed', '44', '--device', 'cpu', '--dataset', 'data/phase1a/v0.4.1-d1-train-view', '--output', 'results/phase1a/recovery-r003', '--authorization', 'authorization/phase1a_recovery_r003.json')
    thread_env = @{ OMP_NUM_THREADS = $env:OMP_NUM_THREADS; MKL_NUM_THREADS = $env:MKL_NUM_THREADS; CUDA_VISIBLE_DEVICES = $env:CUDA_VISIBLE_DEVICES }
    started_at = $started.ToString('o')
    finished_at = $ended.ToString('o')
    command_wall_seconds = [Math]::Round(($ended - $started).TotalSeconds, 3)
    exit_code = $exit
    supervisor_pid = $p.Id
    trainer_pid = $trainerPid
    observed_peak_working_set_bytes = $peak
    peak_method = 'Sampled Windows PeakWorkingSet64 of the immediate trainer child every 500 ms'
    stdout = $stdout
    stderr = $stderr
}
$json = $payload | ConvertTo-Json -Depth 5
[System.IO.File]::WriteAllText($meta, $json, (New-Object System.Text.UTF8Encoding($false)))
exit $exit
