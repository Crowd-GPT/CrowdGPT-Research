"""Run two real Fixed-A workers over TCP in GPU-enabled Docker containers."""
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import uuid

from network_bench import command, netem

HERE = Path(__file__).resolve().parent
WORKERS = 2
HORIZON = 64
ROUNDS = 2
SEED = 17
PARAM_BYTES = 1_827_072 * 4
PORT = 9073


def send(connection, payload):
    connection.sendall(hashlib.sha256(payload).digest())
    connection.sendall(payload)


def receive(connection):
    digest = connection.recv(32, socket.MSG_WAITALL)
    payload = bytearray(PARAM_BYTES)
    view = memoryview(payload)
    pos = 0
    while pos < len(payload):
        copied = connection.recv_into(view[pos:])
        if not copied:
            raise EOFError("Incomplete tensor")
        pos += copied
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("Tensor checksum mismatch")
    return payload


def server():
    import numpy as np

    def collect(connection, index):
        deltas[index] = receive(connection)

    def distribute(connection):
        send(connection, average)

    with socket.create_server(("0.0.0.0", PORT)) as listener:
        listener.settimeout(180)
        print("ready", flush=True)
        clients = [listener.accept()[0] for _ in range(WORKERS)]
        for connection in clients:
            connection.settimeout(180)
        try:
            for index in range(1, ROUNDS + 1):
                now = time.monotonic()
                deltas = [None] * WORKERS
                threads = [threading.Thread(target=collect, args=(connection, worker))
                           for worker, connection in enumerate(clients)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                if any(delta is None for delta in deltas):
                    raise ValueError("A worker failed to deliver a tensor")
                received = time.monotonic()
                arrays = [np.frombuffer(delta, dtype="<f4") for delta in deltas]
                if not all(np.isfinite(array).all() for array in arrays):
                    raise ValueError("Nonfinite delta")
                average = np.stack(arrays).mean(axis=0).astype("<f4", copy=False).tobytes()
                threads = [threading.Thread(target=distribute, args=(connection,)) for connection in clients]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                print(json.dumps(dict(role="server", round=index, receive_s=received-now,
                                      digest=hashlib.sha256(average).hexdigest(),
                                      upload_bytes=WORKERS*PARAM_BYTES)), flush=True)
        finally:
            for client in clients:
                client.close()


def worker(worker_id):
    import numpy as np
    import torch
    from torch.nn.utils import parameters_to_vector
    from learning_bench import STEPS, evaluate, install, load_model, optimizer, step, trainable
    from pilot12 import data

    training = data("more12", STEPS * WORKERS * 16)
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(211))
    training = training[order].reshape(STEPS, WORKERS, 16, -1)
    validation = data("val", 512)
    model = load_model(SEED)
    parameters = trainable(model)
    opt = optimizer(parameters)
    initial = evaluate(model, validation)
    with socket.create_connection(("coordinator", PORT), timeout=180) as connection:
        for index in range(ROUNDS):
            start = index * HORIZON
            begin = time.monotonic()
            values = parameters_to_vector(parameters).detach()
            for local_step in range(start, start + HORIZON):
                step(model, parameters, opt, training[local_step, worker_id], local_step)
            update = (parameters_to_vector(parameters).detach() - values).cpu().numpy().astype("<f4")
            completed = time.monotonic()
            send(connection, update.tobytes())
            delta = receive(connection)
            transmitted = time.monotonic()
            install(values + torch.from_numpy(np.frombuffer(delta, dtype="<f4")).cuda(), parameters)
            loss = evaluate(model, validation)
            print(json.dumps(dict(role="worker", worker=worker_id, round=index+1, val=loss, initial=initial,
                                  train_s=completed-begin, sync_s=transmitted-completed,
                                  uploaded_bytes=PARAM_BYTES, downloaded_bytes=PARAM_BYTES,
                                  visible_sms=torch.cuda.get_device_properties(0).multi_processor_count,
                                  digest=hashlib.sha256(delta).hexdigest())), flush=True)


def host(python_base, repo, mps_pipe, rate):
    network = "crowd-training-" + uuid.uuid4().hex[:10]
    command("docker", "network", "create", "--internal", network)
    containers = []
    processes = []
    site = Path(sys.executable).parent.parent / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    python = f"/opt/host-python/bin/python{sys.version_info.major}.{sys.version_info.minor}"

    def start(name, gpu):
        gpu_flags = ["--gpus", "all", "-v", f"{mps_pipe}:{mps_pipe}",
                     "-e", f"CUDA_MPS_PIPE_DIRECTORY={mps_pipe}",
                     "-e", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50"] if gpu else []
        container = command("docker", "run", "-d", "--network", network, "--network-alias", name,
                            "-v", f"{HERE}:/bench:ro", "-v", f"{repo}:/repo:ro", "-w", "/bench",
                            "-v", f"{python_base}:/opt/host-python:ro", "-v", f"{site}:/packages:ro",
                            "-e", "PYTHONPATH=/repo:/packages", *gpu_flags, "ubuntu:24.04", "sleep", "600")
        containers.append(container)
        netem(container, rate if gpu else 100, 10)
        return container

    def execute(container, *args):
        process = subprocess.Popen(["docker", "exec", container, python, "/bench/docker_training.py", *args],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        processes.append(process)
        return process

    try:
        coordinator = start("coordinator", False)
        workers = [start(f"worker-{index}", True) for index in range(WORKERS)]
        service = execute(coordinator, "server")
        if service.stdout.readline().strip() != "ready":
            raise RuntimeError(service.communicate()[1])
        workers_running = [execute(container, "worker", str(index)) for index, container in enumerate(workers)]
        for process in [*workers_running, service]:
            output, error = process.communicate(timeout=240)
            if process.returncode:
                raise RuntimeError(error)
            for line in output.splitlines():
                record = json.loads(line)
                print(json.dumps(dict(upload_mbit=rate, **record)), flush=True)
    finally:
        if containers:
            command("docker", "rm", "-f", *containers)
        command("docker", "network", "rm", network)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "server":
        server()
    elif mode == "worker":
        worker(int(args[0]))
    else:
        host(*args[:3], int(args[3]))
