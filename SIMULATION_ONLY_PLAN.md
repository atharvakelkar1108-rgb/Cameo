# Finishing the project with no Raspberry Pi (simulation only)

An online Raspberry Pi simulator cannot run this project (it needs a Linux shell, the
model files, a camera, and meaningful memory/speed numbers; see `RUN_GUIDE.md` section K).
You do not need one. Everything below runs on your laptop, and the Pi 3 is covered by
a **simulation of its limits**, clearly labelled as such.

All commands: PowerShell, project root, virtual environment active.

## 1. Set up and verify
```powershell
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest tests -q
```

## 2. Check that INT8 captions work (once)
```powershell
python scripts/11_diagnose_int8.py "C:\path\to\a\photo.jpg"
```

## 3. Benchmark the models on your PC
Quick version first (a few minutes per model), then the full run if you have time:
```powershell
python scripts/12_benchmark_variants.py --n-samples 20
python scripts/12_benchmark_variants.py
```
This replaces your old, inconsistent numbers (the old memory figures made INT8 look
bigger than FP32). The report in step 6 marks any old-format result as untrustworthy.

## 4. Measure the model that would run on the Pi (GGUF) on your PC
1. Download a Windows CPU build of llama.cpp (GitHub releases) and start the server:
   ```powershell
   .\llama-server.exe -hf ggml-org/SmolVLM-256M-Instruct-GGUF --port 8080 -c 2048 -np 1
   ```
2. In a second window:
   ```powershell
   python scripts/13_check_gguf.py --name q8_0 --n-samples 20
   ```
   It records caption validity, latency and the **server's peak memory**, which is
   the number that matters for fitting in 1 GB. Repeat with another quantization if you
   want to compare (see `PI_SETUP.md`).

## 5. Rehearse the camera pipeline with your webcam (optional but impressive)
```powershell
python scripts/pi/camera_events.py --source webcam --out rehearsal_1
```
Open http://localhost:8000 and walk in and out of view. Details: `PC_REHEARSAL.md`.

## 6. Generate the simulated-Pi report
```powershell
python scripts/14_simulated_pi_report.py
```
This writes `results\pi_simulation_report.md`: the simulated device (1 GB, 4 cores, with a
stated OS reserve), which models fit, what the resource-aware selector chooses for every
priority mode, the PC-measured quality and speed, and a limitations section. You can
change the assumptions, e.g. `--os-reserve 200` or `--ram-total 1024 --cores 4`.

## 7. Demo
```powershell
python webapp/app.py
```
Open http://127.0.0.1:5000 for captioning/VQA, live video and the device simulation
(`/api/simulate-selection`; also `python scripts/07_resource_selector.py --ram 874 --cores 4`).

## 8. What to say in your report (be accurate)
You can say:
* The system was developed and evaluated on a PC; deployment on a Raspberry Pi 3 (1 GB)
  was **assessed by simulation**: measured memory against a 1 GB budget, and the
  selector's decisions under simulated resources.
* The model intended for the Pi is the GGUF build run through llama.cpp; its measured memory
  was X MB, so it fits / does not fit the simulated budget.

Do **not** say the system "runs on a Raspberry Pi 3" or quote Pi speeds, because that was
not measured. A sentence such as "Hardware validation was not completed because the
device could not be reached over the network; it is listed as future work" is honest and
fine.

## 9. If a simulator is required by your course
Browser simulators (Wokwi for the Pico, Velxio's emulated Pi 3) can show a hardware
wiring or GPIO diagram. They cannot run the model, the camera or llama.cpp, so use
them only for an illustration, never for results.

## 10. If your laptop is too slow
A free cloud notebook (for example Google Colab) can run steps 3 and 4's benchmarks
on its CPU. It has no webcam. I have not tested the project there.
