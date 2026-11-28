# TinyML Gesture Recognition on STM32

> Real-time gesture recognition on a **Cortex-M4 @ 80 MHz (STM32L476RG)**: a 1D-CNN trained in PyTorch, quantized to int8 and deployed with X-CUBE-AI. Benchmarked against the same model on a laptop CPU, iGPU and NPU (AMD Ryzen AI).

<!-- DEMO GIF here -->

## Results
| Model | Accuracy | Latency (MCU) | Flash | RAM |
|---|---|---|---|---|
| float32 | – | – | – | – |
| int8 (PTQ) | – | – | – | – |

## Pipeline
1. **Capture** — IMU sampled at 100 Hz by a hardware timer, streamed over UART (`firmware/`, `tools/record.py`)
2. **Train** — 1D-CNN on 2 s windows, 5 classes (`training/`)
3. **Quantize** — post-training int8 quantization, ONNX export
4. **Deploy** — X-CUBE-AI C code generation, on-device inference, latency measured with the DWT cycle counter

## Reproduce
```bash
uv sync
uv run python tools/record.py --port COM5
```
