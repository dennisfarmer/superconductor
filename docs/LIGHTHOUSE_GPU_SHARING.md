# Sharing the lh2300 GPUs

With two L40S cards on lh2300, the music server can have one card to itself while the client's processes (tracking, describe, Ollama, conducting, MIDI) share the other. A Lighthouse allocation puts every GPU in the same compute mode, so you can't make one card exclusive and the other shared. Instead, put the allocation in **shared** (`Default`) mode and give each process only one card with `CUDA_VISIBLE_DEVICES`.

## Running it

Every run rule in the client `Makefile` takes an optional `GPU=x`. It runs that rule with `CUDA_VISIBLE_DEVICES=x` (and `CUDA_DEVICE_ORDER=PCI_BUS_ID`, so `x` is the index `nvidia-smi` shows). Leave `GPU` out and nothing changes: every process sees every GPU.

From the clones:

```bash
cd superconductor_client
make server GPU=0                 # terminal 1: MRT2 on GPU 0
make client GPU=1 DESCRIBE=1      # terminal 2: everything else on GPU 1
```

With the Singularity images:

```bash
cd superconductor_client
make server-singularity GPU=0                 # runs ../superconductor_server's make server-singularity
make client-singularity GPU=1 DESCRIBE=1
```

`make server-singularity` in the client checkout calls the server checkout's own rule, so `GPU=0` applies to it. In the server checkout, `CUDA_VISIBLE_DEVICES=0 make server-singularity` does the same, because `singularity run` passes the environment on.

Outside the container, the describe server expects Ollama to be running already. Start it on the client's card too:

```bash
CUDA_VISIBLE_DEVICES=1 ollama serve
```

Other rules that accept `GPU=x`: `describe`, `midi`, `atlas`, `conduct`, `conduct-remote`, `client-local`, `client-remote`, `vision`, `client-singularity-dev`.

## Why both sides need it

- **The server has to be pinned too.** JAX reserves most of the memory of every GPU it can see when it starts. A server started without `GPU=0` takes most of GPU 1's memory as well.
- **The client side is several processes.** In exclusive mode only one process can open a card, so tracking, the describe server and Ollama could not all share GPU 1. Shared mode lets them, and `CUDA_VISIBLE_DEVICES` keeps all of them off GPU 0.
- A process can't open a GPU that `CUDA_VISIBLE_DEVICES` hides. In your own allocation every process is yours, so this keeps the server alone on GPU 0 just as exclusive mode would.

## How the client chooses a device

`[tracking].device = "shared"` in `superconductor_client/tracking/collab.toml` covers detection (YOLOE + BoT-SORT in compatibility mode). On Linux, recognition (DINO) uses the same rule when `embed_device` is unset. `superconductor_client/torch_device.py` asks `nvidia-smi` for the compute mode of the first visible GPU:

| Compute mode | Device |
|---|---|
| `Default` (shared) | `cuda` |
| `Exclusive_Process` or `Prohibited` | `cpu`, so the music server keeps the card |
| no GPU, or no `nvidia-smi` (a Mac) | `cpu` |

So `make client GPU=1` in a shared allocation puts tracking on GPU 1. In an exclusive allocation, tracking stays on CPU whatever `GPU` is.

The describe server does not check the compute mode. It only checks whether it can open a CUDA device. In an exclusive allocation without `GPU=x`, it can take the music server's card if it starts first.

## Checking it

```bash
nvidia-smi --query-gpu=index,compute_mode --format=csv   # Default on both cards = shared
nvidia-smi                                                # the Processes table shows which card each process is on
```

The Services tab of the tracking page (http://localhost:9100/prompts) shows the device for Detection and Recognition (`on cuda` or `on cpu`).

## The container

`make client-singularity GPU=1` passes `CUDA_VISIBLE_DEVICES=1` into the image, and every service in it inherits that. The image's own `SC_DESCRIBE_GPU` is for exclusive mode: it moves only Ollama and the describe server to another card. Don't combine it with `GPU=x`. Inside `GPU=1` the only visible card is index 0, so `SC_DESCRIBE_GPU=1` would point at nothing.

## Adding a make rule

A new rule that starts a process on lh2300 puts `$(GPU_ENV)` in front of its command, or `$(GPU_SINGULARITY)` among the `singularity run` options, so it honors `GPU=x`:

```make
my-service: check-env
	$(GPU_ENV) $(IN_ENV) python -m superconductor_client.my_service $(ARGS)
```

Both are empty when `GPU` is unset, so the rule behaves as before.
