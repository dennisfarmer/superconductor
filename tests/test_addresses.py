"""addresses.toml is the only list of music-server addresses."""
import tempfile
import unittest
from pathlib import Path

from superconductor_client.addresses import AddressError, load_place

ROOT = Path(__file__).resolve().parents[1] / "superconductor_client" / "addresses.toml"


class AddressesTest(unittest.TestCase):
    def test_shipped_places(self):
        local = load_place("local", ROOT)
        self.assertEqual(local.direct, local.browser)
        self.assertEqual(local.direct.input, "ws://localhost:9000/stream/input")
        self.assertEqual(local.browser.playback, "ws://localhost:9000/stream/playback")
        self.assertEqual(local.direct.http, "http://localhost:9000")

        cluster = load_place("cluster", ROOT)
        self.assertEqual(cluster.direct.input, "ws://localhost:9000/stream/input")
        self.assertEqual(cluster.direct.http, "http://localhost:9000")
        self.assertEqual(cluster.browser.playback, "ws://server.localhost:8080/stream/playback")
        self.assertEqual(cluster.browser.http, "http://server.localhost:8080")
        self.assertIn(("WS playback", cluster.browser.playback), cluster.service_endpoints())
        self.assertIn(("WS input", cluster.direct.input), cluster.service_endpoints())
        self.assertIn(("page", "http://server.localhost:8080/tempo"), cluster.service_endpoints())

        moved = load_place("cluster", ROOT, gateway_port="9090")
        self.assertEqual(moved.browser.http, "http://server.localhost:9090")
        self.assertEqual(moved.direct.http, "http://localhost:9000")

        docker = load_place("docker", ROOT)
        self.assertEqual(docker.direct.input, "ws://host.docker.internal:9000/stream/input")
        self.assertEqual(docker.browser.playback, "ws://localhost:9000/stream/playback")

    def test_unknown_name_lists_the_file(self):
        with self.assertRaises(AddressError) as caught:
            load_place("third-machine", ROOT)
        self.assertIn("cluster", str(caught.exception))
        self.assertIn("local", str(caught.exception))

    def test_a_bad_address_is_refused(self):
        text = """
[local]
[local.direct]
input = "ws://localhost:9000/stream"
playback = "ws://localhost:9000/stream/playback"
http = "http://localhost:9000"
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "addresses.toml"
            path.write_text(text)
            with self.assertRaises(AddressError):
                load_place("local", path)


if __name__ == "__main__":
    unittest.main()
