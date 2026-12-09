import io
from pathlib import Path
import tempfile
import unittest
from PIL import Image

from scripts.collab_demo.media import completed_frames


buffer=io.BytesIO()
Image.new('RGB',(1,1)).save(buffer,format='PNG')
PNG=buffer.getvalue()


class MediaCompletionTest(unittest.TestCase):
    def test_waits_for_every_requested_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            (directory/'00000.png').write_bytes(PNG)
            self.assertIsNone(completed_frames(directory,2))
            (directory/'00001.png').write_bytes(PNG[:-8])
            self.assertIsNone(completed_frames(directory,2))
            (directory/'00001.png').write_bytes(PNG)
            self.assertEqual(completed_frames(directory,2),
                             [directory/'00000.png',directory/'00001.png'])

    def test_invalid_file_is_not_a_completed_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            (directory/'00000.png').write_bytes(b'not a PNG')
            self.assertIsNone(completed_frames(directory,1))


if __name__=='__main__': unittest.main()
