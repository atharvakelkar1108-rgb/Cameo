#!/usr/bin/env python3
"""Find a Raspberry Pi on your local network (works on Windows, Linux, macOS).

Why this exists: "something answers on this IP" does not mean it is your Pi. It
could be a phone, TV or laptop. A Raspberry Pi can be recognised by its network
card's MAC address: every Pi board uses one of a few manufacturer prefixes
(b8:27:eb, dc:a6:32, e4:5f:01, d8:3a:dd, 2c:cf:67, 28:cd:c1). Phones and laptops
usually use a randomised "private" address instead, which this tool flags.

Usage (project root, venv active):
    python scripts/pi/find_pi.py                    # scan and show every device
    python scripts/pi/find_pi.py --subnet 192.168.29

Fallback if no Pi prefix shows up (compare the network with the Pi OFF and ON):
    python scripts/pi/find_pi.py --save before.json     # Pi powered OFF
    python scripts/pi/find_pi.py --compare before.json  # Pi powered ON, wait 3 min

Only scans your own /24 network (254 addresses) with ping and the ARP table.
"""

import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PI_PREFIXES = {
    "b8:27:eb": "Raspberry Pi 1/2/3",
    "dc:a6:32": "Raspberry Pi 4 / Zero 2",
    "e4:5f:01": "Raspberry Pi 4 / 400 / CM4",
    "d8:3a:dd": "Raspberry Pi 5 / newer",
    "2c:cf:67": "Raspberry Pi (newer)",
    "28:cd:c1": "Raspberry Pi (newer)",
}

MAC_RE = r"((?:[0-9a-fA-F]{1,2}[:-]){5}[0-9a-fA-F]{1,2})"
WINDOWS_ARP = re.compile(r"^\s*(\d+\.\d+\.\d+\.\d+)\s+" + MAC_RE + r"\s+(\w+)\s*$")
UNIX_ARP = re.compile(r"\((\d+\.\d+\.\d+\.\d+)\)\s+at\s+" + MAC_RE)


def normalize_mac(mac):
    parts = re.split(r"[:-]", mac.strip().lower())
    return ":".join(part.zfill(2) for part in parts)


def parse_arp(text):
    """Return {ip: mac} from `arp -a` output (Windows, Linux or macOS format)."""
    devices = {}
    for line in text.splitlines():
        match = WINDOWS_ARP.match(line)
        if match:
            ip, mac, kind = match.groups()
            if kind.lower() == "dynamic":          # skip static/multicast entries
                devices[ip] = normalize_mac(mac)
            continue
        match = UNIX_ARP.search(line)
        if match:
            ip, mac = match.groups()
            devices[ip] = normalize_mac(mac)
    devices = {ip: mac for ip, mac in devices.items()
               if mac not in ("ff:ff:ff:ff:ff:ff", "00:00:00:00:00:00")
               and not mac.startswith("01:00:5e")}   # multicast
    return devices


def is_private_mac(mac):
    """Locally administered (randomised) address: bit 0x02 of the first byte."""
    return bool(int(mac.split(":")[0], 16) & 0x02)


def classify(mac):
    prefix = mac[:8]
    if prefix in PI_PREFIXES:
        return "RASPBERRY PI", PI_PREFIXES[prefix]
    if is_private_mac(mac):
        return "private/random MAC", "typically a phone, tablet or laptop - not a Pi"
    return "other", "another manufacturer's device"


def local_ip():
    """The laptop's own LAN address (no packets are sent)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return sock.getsockname()[0]
    finally:
        sock.close()


def ping(ip):
    flags = ["-n", "1", "-w", "400"] if sys.platform == "win32" else ["-c", "1", "-W", "1"]
    subprocess.run(["ping", *flags, ip], stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)


def arp_text():
    return subprocess.run(["arp", "-a"], capture_output=True, text=True).stdout


def port_open(ip, port=22, timeout=0.6):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def scan(prefix, ping_fn=ping, arp_fn=arp_text, port_fn=port_open, workers=64):
    """Ping the /24 so the ARP table fills, then read it. Returns a list of dicts."""
    addresses = [f"{prefix}.{n}" for n in range(1, 255)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(ping_fn, addresses))
    time.sleep(0.5)
    table = {ip: mac for ip, mac in parse_arp(arp_fn()).items()
             if ip.startswith(prefix + ".")}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        ssh = dict(zip(table, pool.map(port_fn, table)))
    results = []
    for ip in sorted(table, key=lambda a: int(a.rsplit(".", 1)[1])):
        kind, note = classify(table[ip])
        results.append({"ip": ip, "mac": table[ip], "kind": kind, "note": note,
                        "ssh_port_open": ssh[ip]})
    return results


def report(results, own_ip=None):
    print(f"{'IP address':16s} {'MAC address':18s} {'SSH port 22':12s} What it is")
    print("-" * 78)
    for r in results:
        mark = ">>" if r["kind"] == "RASPBERRY PI" else "  "
        ssh = "open" if r["ssh_port_open"] else "closed"
        you = "  (this laptop)" if r["ip"] == own_ip else ""
        print(f"{mark} {r['ip']:14s} {r['mac']:18s} {ssh:12s} {r['kind']}: {r['note']}{you}")
    pis = [r for r in results if r["kind"] == "RASPBERRY PI"]
    print()
    if pis:
        for r in pis:
            state = ("SSH is running - connect with:  ssh <user>@" + r["ip"]
                     if r["ssh_port_open"] else
                     "the Pi is on your network but SSH (port 22) is closed: "
                     "SSH is not enabled yet, or it is still booting (wait a minute and re-run)")
            print(f"FOUND a Raspberry Pi at {r['ip']}: {state}")
    else:
        print("NO Raspberry Pi found on this network.")
        print("Any 'Connection refused' you got from the addresses above came from OTHER "
              "devices (phones, TV, ...), not from the Pi.")
        print("The Pi has not joined this network. SSH settings cannot fix that - see "
              "PI_SSH_TROUBLESHOOTING.md (LAN cable to the router is the most reliable way).")


def compare(before, after):
    old = {r["mac"] for r in before}
    return [r for r in after if r["mac"] not in old]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subnet", help="first three numbers, e.g. 192.168.29 (default: auto)")
    parser.add_argument("--save", help="save the scan to this file (do it with the Pi OFF)")
    parser.add_argument("--compare", help="show only devices not in this saved scan")
    args = parser.parse_args(argv)

    own = None
    prefix = args.subnet
    if not prefix:
        own = local_ip()
        prefix = own.rsplit(".", 1)[0]
    missing = [tool for tool in ("ping", "arp") if shutil.which(tool) is None]
    if missing:
        sys.exit("This tool needs the '" + "' and '".join(missing) + "' command(s), which "
                 "were not found. On Windows they are built in (open a normal PowerShell "
                 "window); on Linux install net-tools / iputils-ping.")
    print(f"Scanning {prefix}.1 - {prefix}.254 (about 10-20 seconds) ...\n")
    results = scan(prefix)

    if args.save:
        with open(args.save, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print(f"Saved {len(results)} devices to {args.save}. Now power the Pi ON, wait about "
              f"3 minutes and run:\n    python scripts/pi/find_pi.py --compare {args.save}")
        return results
    if args.compare:
        with open(args.compare, encoding="utf-8") as handle:
            new = compare(json.load(handle), results)
        print(f"Devices that appeared since {args.compare}:\n")
        if new:
            report(new, own)
        else:
            print("None. The Pi has not joined the network.")
        return new
    report(results, own)
    return results


if __name__ == "__main__":
    main()
