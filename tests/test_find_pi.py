import contextlib
import importlib.util
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load():
    spec = importlib.util.spec_from_file_location("find_pi", ROOT / "scripts" / "pi" / "find_pi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Real `arp -a` output copied from the user's own troubleshooting log (Windows format).
REAL_WINDOWS_ARP = """
Interface: 192.168.29.26 --- 0x16
  Internet Address      Physical Address      Type
  192.168.29.1          f0-ed-b8-ef-46-62     dynamic
  192.168.29.16         a6-c5-6a-a3-cb-d9     dynamic
  192.168.29.128        e2-8d-28-d8-2b-c8     dynamic
  192.168.29.242        a2-1d-ca-8b-ac-36     dynamic
  224.0.0.22            01-00-5e-00-00-16     static
  224.0.0.251           01-00-5e-00-00-fb     static
  255.255.255.255       ff-ff-ff-ff-ff-ff     static
Interface: 192.168.137.1 --- 0x2f
  Internet Address      Physical Address      Type
  192.168.137.255       ff-ff-ff-ff-ff-ff     static
"""

LINUX_ARP = """? (192.168.1.20) at b8:27:eb:12:34:56 [ether] on wlan0
? (192.168.1.1) at 3c:52:a1:00:11:22 [ether] on wlan0
"""


class FindPiTests(unittest.TestCase):
    def setUp(self):
        self.fp = load()

    def test_real_log_candidates_are_not_raspberry_pis(self):
        # The three devices the earlier SSH attempts targeted (.16 .128 .242).
        table = self.fp.parse_arp(REAL_WINDOWS_ARP)
        for ip in ("192.168.29.16", "192.168.29.128", "192.168.29.242"):
            kind, _ = self.fp.classify(table[ip])
            self.assertEqual(kind, "private/random MAC", ip)

    def test_parser_skips_static_multicast_and_broadcast_entries(self):
        table = self.fp.parse_arp(REAL_WINDOWS_ARP)
        self.assertEqual(sorted(table), ["192.168.29.1", "192.168.29.128",
                                         "192.168.29.16", "192.168.29.242"])

    def test_router_is_other_manufacturer(self):
        table = self.fp.parse_arp(REAL_WINDOWS_ARP)
        self.assertEqual(self.fp.classify(table["192.168.29.1"])[0], "other")

    def test_raspberry_pi_prefixes_are_recognised_in_all_arp_formats(self):
        self.assertEqual(self.fp.classify("b8:27:eb:12:34:56")[0], "RASPBERRY PI")
        windows = self.fp.parse_arp("  10.0.0.7   DC-A6-32-01-02-03   dynamic\n")
        self.assertEqual(self.fp.classify(windows["10.0.0.7"])[0], "RASPBERRY PI")
        unix = self.fp.parse_arp(LINUX_ARP)
        self.assertEqual(self.fp.classify(unix["192.168.1.20"])[0], "RASPBERRY PI")

    def test_private_mac_detection(self):
        for mac in ("a2:00:00:00:00:00", "e2:00:00:00:00:00", "a6:00:00:00:00:00",
                    "02:00:00:00:00:00"):
            self.assertTrue(self.fp.is_private_mac(mac), mac)
        for mac in ("b8:27:eb:00:00:00", "f0:ed:b8:00:00:00", "dc:a6:32:00:00:00"):
            self.assertFalse(self.fp.is_private_mac(mac), mac)

    def test_mac_normalisation_pads_short_octets(self):
        self.assertEqual(self.fp.normalize_mac("B8-27-EB-1-2-3"), "b8:27:eb:01:02:03")

    def run_scan(self, arp, ssh_open=()):
        pings = []
        results = self.fp.scan("192.168.29", ping_fn=pings.append, arp_fn=lambda: arp,
                               port_fn=lambda ip: ip in ssh_open, workers=4)
        return results, pings

    def test_scan_pings_the_whole_subnet_and_reports(self):
        results, pings = self.run_scan(REAL_WINDOWS_ARP)
        self.assertEqual(len(pings), 254)
        self.assertEqual(len(results), 4)
        self.assertFalse(any(r["kind"] == "RASPBERRY PI" for r in results))

    def test_report_says_no_pi_found_and_explains_refused(self):
        results, _ = self.run_scan(REAL_WINDOWS_ARP)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.fp.report(results, own_ip="192.168.29.26")
        text = out.getvalue()
        self.assertIn("NO Raspberry Pi found", text)
        self.assertIn("OTHER devices", text)

    def test_report_finds_the_pi_and_tells_whether_ssh_is_open(self):
        arp = REAL_WINDOWS_ARP + "  192.168.29.77   b8-27-eb-aa-bb-cc   dynamic\n"
        for ssh_open, expect in (((), "SSH (port 22) is closed"),
                                 (("192.168.29.77",), "SSH is running")):
            results, _ = self.run_scan(arp, ssh_open)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.fp.report(results)
            self.assertIn("FOUND a Raspberry Pi at 192.168.29.77", out.getvalue())
            self.assertIn(expect, out.getvalue())

    def test_other_subnets_are_ignored(self):
        results, _ = self.run_scan(REAL_WINDOWS_ARP + "  10.9.9.9  b8-27-eb-aa-bb-cc  dynamic\n")
        self.assertNotIn("10.9.9.9", [r["ip"] for r in results])

    def test_missing_ping_or_arp_gives_a_clear_message_not_a_traceback(self):
        from unittest.mock import patch
        with patch.object(self.fp.shutil, "which", return_value=None):
            with self.assertRaises(SystemExit) as caught:
                self.fp.main(["--subnet", "192.168.29"])
        self.assertIn("ping", str(caught.exception))

    def test_compare_reports_only_new_devices(self):
        before, _ = self.run_scan(REAL_WINDOWS_ARP)
        after, _ = self.run_scan(REAL_WINDOWS_ARP + "  192.168.29.55  02-aa-bb-cc-dd-ee  dynamic\n")
        new = self.fp.compare(before, after)
        self.assertEqual([r["ip"] for r in new], ["192.168.29.55"])


if __name__ == "__main__":
    unittest.main()
