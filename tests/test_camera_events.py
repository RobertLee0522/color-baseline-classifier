import tempfile
import unittest
from pathlib import Path

from camera_source import StreamHealth, describe_network_links


class StreamHealthTests(unittest.TestCase):
    def test_steady_stream_logs_nothing(self):
        health = StreamHealth(0.0)
        with self.assertNoLogs("camera_events"):
            for step in range(1, 100):
                health.frame_ok(step * 0.05)
                health.tick(step * 0.05)

    def test_outage_logged_once_then_recovery(self):
        health = StreamHealth(0.0, diagnostics=lambda: "eth0 網路線未連接")
        health.frame_ok(1.0)
        health.frame_bad("missing-packets", 1.5)
        with self.assertLogs("camera_events", "INFO") as logs:
            health.tick(4.5)   # 3.5 s silent -> outage
            health.tick(5.0)   # still out: no second report
            health.frame_ok(11.0)
        self.assertEqual(len(logs.output), 2)
        self.assertIn("影像中斷", logs.output[0])
        self.assertIn("封包遺失 1 張", logs.output[0])
        self.assertIn("eth0 網路線未連接", logs.output[0])
        self.assertIn("影像恢復：中斷 10 秒後", logs.output[1])
        self.assertEqual(health.outages, 1)
        self.assertIn("中斷 1 次共 10 秒", health.summary(12.0))

    def test_incomplete_frames_summarised_each_window(self):
        health = StreamHealth(0.0)
        for step in range(1, 60):
            health.frame_ok(float(step))
            health.frame_bad("timeout", float(step) + 0.5)
            health.tick(float(step))
        with self.assertLogs("camera_events", "WARNING") as logs:
            health.frame_ok(60.0)
            health.tick(60.0)
        self.assertIn("59 張影像不完整", logs.output[0])
        self.assertIn("逾時 59 張", logs.output[0])

    def test_long_outage_reported_again_at_summary(self):
        health = StreamHealth(0.0)
        with self.assertLogs("camera_events", "WARNING") as logs:
            health.tick(4.0)
            health.tick(60.0)
        self.assertIn("影像仍中斷", logs.output[1])


class NetworkLinkTests(unittest.TestCase):
    def test_reports_cable_state_of_wired_interfaces_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, carrier in (("eth0", "1"), ("eth1", "0"), ("wlan0", "1")):
                (root / name).mkdir()
                (root / name / "carrier").write_text(carrier + "\n")
            (root / "enp1s0").mkdir()  # down interface: carrier unreadable
            self.assertEqual(
                describe_network_links(root), "enp1s0 網路線未連接，eth0 已連線，eth1 網路線未連接",
            )


if __name__ == "__main__":
    unittest.main()
