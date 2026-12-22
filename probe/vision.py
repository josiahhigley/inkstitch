import sys
import time
import traceback

import numpy as np

try:
    import Quartz
    import Vision
    from Foundation import NSURL
    start = time.time()
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(sys.argv[1]), None)
    request = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    print("perform", handler.performRequests_error_([request], None))
    results = request.results()
    print("results", len(results or []))
    if results:
        result = results[0]
        print("instances", result.allInstances().count())
        answer = result.generateScaledMaskForImageForInstances_fromRequestHandler_error_(result.allInstances(), handler, None)
        print("answer", type(answer), [type(part).__name__ for part in answer] if isinstance(answer, tuple) else "")
        buffer = answer[0] if isinstance(answer, tuple) else answer
        Quartz.CVPixelBufferLockBaseAddress(buffer, 1)
        width, height = Quartz.CVPixelBufferGetWidth(buffer), Quartz.CVPixelBufferGetHeight(buffer)
        stride, kind = Quartz.CVPixelBufferGetBytesPerRow(buffer), Quartz.CVPixelBufferGetPixelFormatType(buffer)
        base = Quartz.CVPixelBufferGetBaseAddress(buffer)
        print("buffer", width, height, stride, hex(kind), type(base))
        try:
            data = np.frombuffer(base.as_buffer(stride * height), dtype=np.float32).reshape(height, stride // 4)[:, :width]
            print("mask share", float(data.mean()), float(data.min()), float(data.max()), "seconds", round(time.time() - start, 2))
        except Exception:
            traceback.print_exc()
except Exception:
    traceback.print_exc()
