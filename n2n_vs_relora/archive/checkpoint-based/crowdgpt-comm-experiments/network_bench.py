"""Measure raw TCP round transfers in a temporary Docker network."""
import hashlib
import json
import pathlib
import socket
import subprocess
import sys
import threading
import time
import uuid

PORT = 9071
BLOCK = 256 * 1024
PAYLOAD = hashlib.shake_256(b"crowdgpt transport benchmark").digest(BLOCK)
IMAGE = "python:3.12-slim"
HERE = pathlib.Path(__file__).resolve().parent


def send_exact(connection, size):
    for offset in range(0, size, BLOCK):
        connection.sendall(PAYLOAD[:min(BLOCK, size - offset)])


def receive_exact(connection, size):
    expected = hashlib.sha256()
    for offset in range(0, size, BLOCK):
        expected.update(PAYLOAD[:min(BLOCK, size - offset)])
    actual = hashlib.sha256()
    remaining = size
    while remaining:
        chunk = connection.recv(min(BLOCK, remaining))
        if not chunk:
            raise EOFError(f"{remaining} bytes still expected")
        actual.update(chunk)
        remaining -= len(chunk)
    if actual.digest() != expected.digest():
        raise ValueError("Payload checksum mismatch")


def server(workers, upload, download):
    ready = threading.Barrier(workers, timeout=240)
    uploaded = threading.Barrier(workers, timeout=240)
    errors = []

    def serve(connection):
        try:
            with connection:
                connection.settimeout(240)
                ready.wait()
                connection.sendall(b"S")
                receive_exact(connection, upload)
                connection.sendall(b"A")
                uploaded.wait()
                send_exact(connection, download)
        except Exception as error:
            errors.append(repr(error))
            ready.abort()
            uploaded.abort()

    with socket.create_server(("0.0.0.0", PORT)) as listener:
        listener.settimeout(30)
        print("ready", flush=True)
        threads = []
        for _ in range(workers):
            connection, _ = listener.accept()
            thread = threading.Thread(target=serve, args=(connection,))
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
    if errors:
        raise RuntimeError(errors)


def client(host, upload, download):
    with socket.create_connection((host, PORT), timeout=240) as connection:
        if connection.recv(1) != b"S":
            raise RuntimeError("Missing start marker")
        start = time.monotonic()
        send_exact(connection, upload)
        if connection.recv(1) != b"A":
            raise RuntimeError("Missing upload acknowledgement")
        ack = time.monotonic()
        receive_exact(connection, download)
        end = time.monotonic()
    print(json.dumps({"upload_s": ack - start, "after_upload_s": end - ack,
                      "transfer_s": end - start, "start": start, "end": end}))


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def setup(label, workers):
    suffix = uuid.uuid4().hex[:10]
    network = f"crowd-{label}-{suffix}"
    command("docker", "network", "create", "--internal", network)
    containers = []
    try:
        for name in ["server", *(f"worker-{index}" for index in range(workers))]:
            containers.append(command(
                "docker", "run", "-d", "--network", network, "--network-alias", name,
                "--mount", f"type=bind,src={HERE},dst=/bench,readonly", IMAGE, "sleep", "3600",
            ))
        yield containers
    finally:
        if containers:
            command("docker", "rm", "-f", *containers)
        command("docker", "network", "rm", network)


def netem(container, rate, latency):
    pid = command("docker", "inspect", "-f", "{{.State.Pid}}", container)
    command("nsenter", "-t", pid, "-n", "tc", "qdisc", "replace", "dev", "eth0",
            "root", "netem", "delay", f"{latency}ms", "rate", f"{rate}mbit", "limit", "20000")


def shared_ingress(container, rate):
    pid = command("docker", "inspect", "-f", "{{.State.Pid}}", container)
    inside = json.loads(command("nsenter", "-t", pid, "-n", "ip", "-j", "link", "show", "eth0"))
    peer = inside[0]["link_index"]
    devices = json.loads(command("ip", "-j", "-d", "link", "show"))
    interface = next(device for device in devices if device["ifindex"] == peer)
    if interface.get("linkinfo", {}).get("info_kind") != "veth":
        raise ValueError("Expected a Docker veth peer")
    command("tc", "qdisc", "replace", "dev", interface["ifname"], "root", "netem",
            "rate", f"{rate}mbit", "limit", "20000")


def launch(container, *args):
    return subprocess.Popen(
        ["docker", "exec", container, "python", "/bench/network_bench.py", *map(str, args)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def measure(containers, profile, workers, rate, rtt, upload, download, run, shared=None):
    netem(containers[0], 100, rtt // 2)
    for container in containers[1:]:
        netem(container, rate, rtt // 2)
    if shared is not None:
        shared_ingress(containers[0], shared)
    receiver = launch(containers[0], "server", workers, upload, download)
    if receiver.stdout.readline().strip() != "ready":
        raise RuntimeError(receiver.communicate()[1])
    clients = [launch(container, "client", "server", upload, download) for container in containers[1:]]
    records = []
    for process in clients:
        output, error = process.communicate(timeout=260)
        if process.returncode:
            raise RuntimeError(error)
        records.append(json.loads(output))
    _, error = receiver.communicate(timeout=30)
    if receiver.returncode:
        raise RuntimeError(error)
    return dict(profile=profile, workers=workers, upload_mbit=rate, downlink_mbit=100, target_rtt_ms=rtt,
                upload_bytes=upload, download_bytes=download, repeat=run, shared_ingress_mbit=shared,
                round_s=max(record["end"] for record in records) - min(record["start"] for record in records),
                max_upload_s=max(record["upload_s"] for record in records), clients=records)


def bench(profile):
    small = 1_827_072 * 4
    if profile == "small":
        for count in (1, 2, 4):
            for containers in setup(profile, count):
                for rate, rtt in ((100, 20), (10, 20), (10, 100)):
                    for repeat in range(1, 4):
                        print(json.dumps(measure(containers, profile, count, rate, rtt, small, small, repeat)), flush=True)
    elif profile == "7b-sparse":
        for containers in setup(profile, 1):
            print(json.dumps(measure(containers, profile, 1, 100, 20,
                                     round(1.34 * 2**30), 0, 1)), flush=True)
    elif profile == "shared":
        for count in (2, 4):
            for containers in setup(profile, count):
                for cap in (100, 10):
                    for repeat in range(1, 3):
                        print(json.dumps(measure(containers, profile, count, 100, 20,
                                                 small, small, repeat, shared=cap)), flush=True)
    else:
        send = round(114.71 * 2**20)
        receive = 243 * 2**20
        for containers in setup(profile, 1):
            for rate in ((10,) if profile == "e8-slow" else (100, 10)):
                print(json.dumps(measure(containers, profile, 1, rate, 20, send, receive, 1)), flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "server":
        server(*map(int, args))
    elif mode == "client":
        client(args[0], *map(int, args[1:]))
    else:
        bench(mode)
