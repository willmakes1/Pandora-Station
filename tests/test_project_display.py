import base64
from contextlib import nullcontext
import hashlib
import struct
import unittest
from unittest.mock import Mock, patch
import zlib

from pandora import project_display as display


class ProjectDisplayTests(unittest.TestCase):
    def test_first_key_mapping_notify_precedes_sync_reply(self):
        client = object.__new__(display._Display)
        client.send = Mock()
        client.read = Mock(side_effect=(bytes([34]) + bytes(31), bytes([1]) + bytes(31), b''))
        client.sync()
        self.assertEqual(client.read.call_count, 3)

    def test_mapped_tiny_or_offscreen_windows_are_not_app_ready(self):
        client = object.__new__(display._Display)
        client.root = 1
        for width, x, mapped, expected in [(1, 0, 2, False), (64, 0, 0, False),
                                           (64, -64, 2, False), (64, 0, 2, True)]:
            with self.subTest(width=width, x=x, mapped=mapped):
                client.query = Mock(side_effect=(
                    (struct.pack('<16xH', 1), struct.pack('<I', 123)),
                    (struct.pack('<12xH12xB', 1, mapped), b''),
                    (struct.pack('<12xhhHH', x, 0, width, 64), b''),
                ))
                self.assertEqual(client.has_window(), expected)

    def test_validate_whole_batch_before_connection(self):
        first = {'type': 'key', 'key': 'space'}
        for invalid in (
            {'type': 'move', 'x': 1280, 'y': 0},
            {'type': 'click', 'x': 0, 'y': True},
            {'type': 'click', 'x': 0, 'y': 0, 'button': 4},
            {'type': 'key', 'key': 'ctrl+control'},
            {'type': 'key', 'key': 'z', 'display': ':0'},
            {'type': 'scroll', 'delta': 0},
            {'type': 'drag', 'x': 1, 'y': 1, 'to_x': 2},
            {'type': 'wait', 'duration_ms': 6000},
        ):
            with self.subTest(invalid=invalid), patch.object(display, '_connect') as connect:
                result = display.display_request({'actions': [first, invalid]})
                self.assertFalse(result['ok'])
                self.assertEqual(result['executed'], 0)
                connect.assert_not_called()

    def test_cancel_releases_keys_and_reports_executed_prefix(self):
        client = Mock(codes={display._KEYSYMS['ctrl']: 37, ord('s'): 39})
        request = {'actions': [{'type': 'move', 'x': 32, 'y': 8},
                               {'type': 'key', 'key': 'ctrl+s'},
                               {'type': 'click', 'x': 12, 'y': 12}]}
        with patch.object(display, '_connect', return_value=nullcontext(client)):
            result = display.display_request(request, lambda: client.event.call_count == 3)
        self.assertFalse(result['ok'])
        self.assertTrue(result['uncertain'])
        self.assertEqual(result['executed'], 1)
        self.assertEqual([call.args for call in client.event.call_args_list],
                         [(6, 0, 32, 8), (2, 37), (2, 39), (3, 39), (3, 37)])
        client.image.assert_not_called()

    def test_drag_capture_and_pixels(self):
        png = display._png(2, 1, b'\x01\x02\x03\0\x04\x05\x06\0')
        client = Mock()
        client.image.return_value = png
        action = {'type': 'drag', 'x': 5, 'y': 7, 'to_x': 15, 'to_y': 17, 'duration_ms': 0}
        with patch.object(display, '_connect', return_value=nullcontext(client)):
            result = display.display_request({'actions': [action]})
        self.assertTrue(result['ok'])
        self.assertEqual([call.args for call in client.event.call_args_list],
                         [(6, 0, 5, 7), (4, 1), (6, 0, 15, 17), (5, 1)])
        self.assertEqual(result['sha256'], hashlib.sha256(png).hexdigest())
        self.assertEqual(base64.b64decode(result['png_base64']), png)
        self.assertEqual(zlib.decompress(png[41:41 + struct.unpack_from('!I', png, 33)[0]]),
                         b'\0\x03\x02\x01\x06\x05\x04')

    def test_display_lost_after_input_is_uncertain(self):
        client = Mock()
        client.image.side_effect = OSError('Private display disconnected.')
        with patch.object(display, '_connect', return_value=nullcontext(client)):
            result = display.display_request({'actions': [{'type': 'scroll', 'delta': -2}]})
        self.assertTrue(result['uncertain'])
        self.assertEqual(result['executed'], 1)
        self.assertFalse(result['ok'])


if __name__ == '__main__':
    unittest.main()
