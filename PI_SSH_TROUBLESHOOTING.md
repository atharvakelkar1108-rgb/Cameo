# SSH to the Raspberry Pi is not working

Work from the **exact error message** you get. Run this from PowerShell and note what
it prints (use the Pi's IP address instead of the name once you know it):
```powershell
ssh -v youruser@cameopi.local
```

## 0. FIRST: is that IP address really your Pi?
"Connection refused" or "timed out" from an address only tells you about **that
device**. If it is a phone, TV or laptop, it says nothing about the Pi. Never
assume an address belongs to the Pi because it "appeared" in a scan or the ARP table.

Run the finder (project root, venv active). It recognises Raspberry Pi network
cards by their MAC prefix (`b8:27:eb`, `dc:a6:32`, `e4:5f:01`, `d8:3a:dd`,
`2c:cf:67`, `28:cd:c1`) and tells you whether SSH is open on it:
```powershell
python scripts/pi/find_pi.py
```
* **`FOUND a Raspberry Pi at ...`** and SSH open: connect with `ssh youruser@<that ip>`.
* **Found, but SSH closed:** now it really is an SSH problem. Wait a minute (still
  booting) and re-run; if it stays closed, enable SSH (section 6 below).
* **`NO Raspberry Pi found`:** the Pi is **not on your network**. Refused/timeout
  messages from the other addresses came from other devices. No SSH setting or
  `ssh` file can fix this; use a LAN cable (section 5B).
* Devices with a "private/random MAC" are almost always phones, tablets or laptops
  (their address has the "locally administered" bit set).

If the Pi has a random MAC (rare), compare before/after instead:
`python scripts/pi/find_pi.py --save before.json` with the Pi **off**, then power it on,
wait 3 minutes, `python scripts/pi/find_pi.py --compare before.json`.

**Lesson from a real log:** a scan that listed 192.168.29.242 was run while the Pi
was still powered off, and the three addresses tried had private MACs. Every
"connection refused" afterwards was about some other device.

## 1. What the message means

| Message | Meaning | What to do |
|---|---|---|
| `Could not resolve hostname cameopi.local` | Windows cannot look up the name. This does **not** mean the Pi is offline. | Find the Pi's IP (section 3) and use `ssh youruser@192.168.x.x` |
| `Connection timed out` / `No route to host` | The laptop cannot reach the Pi: it is not on the network, or the network blocks it | Sections 2, 4 and 5 |
| `Connection refused` | The Pi is reachable but SSH is not running | SSH was not enabled: re-flash (section 6), or enable it at the Pi's keyboard (section 5D) |
| `Permission denied` | Wrong username or password | Use exactly the user and password set in Imager. Current Raspberry Pi OS has **no** default `pi` / `raspberry` login |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | You re-flashed the card, so the Pi's key changed | `ssh-keygen -R cameopi.local` and `ssh-keygen -R <ip>`, then connect again |
| `Connection closed` / `kex_exchange_identification` | SSH is overloaded or the Pi is still booting | Wait a minute, retry; power-cycle if it persists |
| `'ssh' is not recognized` | The Windows OpenSSH client is missing | Settings > Apps > Optional features > add *OpenSSH Client* |

## 1b. Is SSH switched off, or is it the network? (30-second test)
Raspberry Pi OS keeps SSH off unless you enable it, but "SSH is off" only explains
`Connection refused`. Find the Pi's IP (section 3), then:
```powershell
Test-NetConnection -ComputerName 192.168.x.x -Port 22
```
| Result | Meaning | Fix |
|---|---|---|
| Ping fails and port 22 fails | The Pi is not on your network | Sections 4 and 5 (hotspot / Ethernet) |
| Ping works, `TcpTestSucceeded : False` | Online, but SSH is off | Enable SSH: section 6 (best), or the manual options below |
| `TcpTestSucceeded : True` | SSH is running | The problem is the username/password (`Permission denied`) |

**Enabling SSH by hand (less reliable than re-flashing):**
* *Boot-partition file.* The file must be named exactly `ssh`, empty, **no extension**.
  Windows hides known extensions, so a file you named `ssh` can really be `ssh.txt`:
  turn on File Explorer > View > Show > *File name extensions*. Safe way to create
  it (use your boot drive's letter): `New-Item E:\ssh -ItemType File`. Delete any
  `ssh.txt`. The Pi normally deletes the `ssh` file once it has processed it, so
  not finding it after a boot does not prove it was ignored.
* *On current Raspberry Pi OS there is no default user*, so an `ssh` file alone gives
  `Permission denied`: the user must be created too (Imager does this), and Wi-Fi
  cannot be set by a file any more.
* *At the Pi with a monitor and keyboard:* `sudo systemctl enable --now ssh`.

## 2. Is the Pi alive?
* **Red LED** should be steady. Dim, flickering or off means a power problem (try
  another charger and a short, thick cable; some phone fast-chargers misbehave).
* **Green LED** should flicker during the first minute of boot. If it **never**
  flickers the Pi is not reading the SD card: re-flash, re-seat the card, try another card.
* Give the first boot 3-5 minutes. It is slow on a Pi 3.

## 3. Find its IP address
* Open your router's admin page (often 192.168.0.1 or 192.168.1.1) > connected
  devices, and look for `cameopi` or `raspberrypi`.
* Or on the laptop: `ping -4 cameopi.local` (shows an IPv4 address if the name resolves),
  and `arp -a` (lists devices on your network).
* A phone app such as Fing also lists devices.

## 4. The usual reasons the Pi never joins Wi-Fi
* **College, hostel, office or hotel Wi-Fi is the most common cause.** Many such
  networks use a login page or enterprise (username + password) security, which the
  Pi cannot join from Imager, or they block devices from seeing each other
  ("client isolation"). Use section 5.
* **A Pi 3 (original 3B) only supports 2.4 GHz Wi-Fi.** (The 3B+ supports both.)
  If your router has a separate 5 GHz name, use the 2.4 GHz one.
* Wi-Fi name and password are case sensitive; check them and the **Wi-Fi country**
  in Imager (a missing country keeps the radio blocked).
* **Do not use the old trick of putting `wpa_supplicant.conf` on the card.** It does
  not work on current Raspberry Pi OS (Bookworm). Set Wi-Fi in Imager instead (section 6).
* Windows side: if the laptop's Wi-Fi is set to **Public**, mDNS names (`.local`)
  may be blocked. Settings > Network > your Wi-Fi > set to **Private**. A VPN on the
  laptop can also block the local network: turn it off while testing.

## 5. Ways to connect that avoid the problem
**A. Phone hotspot (easiest).** Turn on your phone's hotspot (2.4 GHz band, simple
name and password). Re-flash with Imager (section 6) giving the hotspot's Wi-Fi
details, and connect the **laptop to the same hotspot**. Hotspots have no isolation.

**B. Ethernet cable to your router.** The Pi 3 gets an address automatically. Then
repeat section 3.

**C. Ethernet cable straight from laptop to Pi.** Both fall back to a link-local
address after about a minute; `ssh youruser@cameopi.local` usually works.

**D. Monitor and keyboard.** Plug in HDMI and a USB keyboard and log in at the Pi.
Then:
```bash
hostname -I                                   # the Pi's IP address
sudo raspi-config                             # Interface Options > SSH > Enable
nmcli device wifi list                        # visible networks
sudo nmcli device wifi connect "NAME" password "PASSWORD"
sudo systemctl enable --now ssh
```

**Do not use the console cable as a network cable.** A "USB to console" cable with an
RJ45 plug is a serial cable, not Ethernet; it cannot join a network. Do **not** wire
it to the Pi's GPIO pins unless you have confirmed it is 3.3 V TTL; many such cables use
RS-232 voltage levels that can damage the Pi.

**Wi-Fi hotspot checklist (Samsung Galaxy):** Settings > Connections > Mobile Hotspot and
Tethering > Mobile Hotspot > Configure: Band **2.4 GHz** (the Pi 3 cannot see 5 GHz),
security **WPA2-Personal** (not WPA3), and turn off any Wi-Fi 6 / "maximise compatibility"
options. Keep the hotspot screen open while the Pi boots.

**Do not share the hotspot or Wi-Fi password in documents or chats**; change it if you have.

## 6. The reliable fix: re-flash with the right settings
Raspberry Pi Imager > choose *Raspberry Pi OS Lite (64-bit)* (not the desktop edition,
not 32-bit: the project guide assumes Lite 64-bit and a 1 GB Pi has no RAM to spare for a
desktop) > **Edit settings**:
hostname, username + password, **Wi-Fi name, password and country**, and under
Services **enable SSH (password authentication)**. Write the card, boot, wait 3-5
minutes, then `ssh-keygen -R cameopi.local` and connect.

## 7. You can proceed without SSH
Everything in `PI_TEST_GUIDE.md` can be typed at the Pi's own keyboard. Only viewing
the status page and fetching photos needs the network; use a USB stick to move files.

## 8. If it still fails
Send me: the exact error from `ssh -v`, whether the red and green LEDs behave as in
section 2, what `ping -4 cameopi.local` prints, which Wi-Fi you use (home, college,
phone hotspot), and the Pi model.
