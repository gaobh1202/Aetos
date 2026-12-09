"""Check completion of asynchronously written viewport PNG files."""
from PIL import Image


def completed_frames(directory, count):
    paths=[directory/f'{i:05d}.png' for i in range(count)]
    for path in paths:
        try:
            with path.open('rb') as stream:
                stream.seek(-12,2)
                if stream.read()!=b'\x00\x00\x00\x00IEND\xaeB`\x82':
                    return None
            with Image.open(path) as image:
                if image.format!='PNG': return None
                image.verify()
        except (OSError,ValueError,SyntaxError):
            return None
    return paths
