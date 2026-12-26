"""Windows file-share retry only; no statistical or numerical patching."""
import pathlib
import time
_original_replace=pathlib.Path.replace
def _replace_with_sharing_retry(self,target):
    for attempt in range(101):
        try:return _original_replace(self,target)
        except PermissionError:
            if attempt==100:raise
            time.sleep(.02)
pathlib.Path.replace=_replace_with_sharing_retry
