import hashlib
from pathlib import Path
def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp(message):print(message,flush=True)
