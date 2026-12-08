"""Generate the private QR for the native iPhone's laptop API."""
import json
from pathlib import Path
from urllib.parse import quote

import cv2


def main():
    folder = Path(__file__).resolve().parents[1] / "runs/professor-action/presentation-rehearsal/phone"
    access = json.loads((folder/"phone-access.json").read_text())
    native = "sonic-professor://pair?url=" + quote(access["laptop_url"],safe="")
    for level in (cv2.QRCodeEncoder_CORRECT_LEVEL_L, cv2.QRCodeEncoder_CORRECT_LEVEL_M,
                  cv2.QRCodeEncoder_CORRECT_LEVEL_Q):
        params = cv2.QRCodeEncoder_Params()
        params.correction_level = level
        matrix = cv2.QRCodeEncoder_create(params).encode(native)
        matrix = cv2.copyMakeBorder(matrix,8,8,8,8,cv2.BORDER_CONSTANT,value=255)
        for scale in (7, 8, 6):
            pixels = cv2.resize(matrix,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
            if cv2.QRCodeDetector().detectAndDecode(pixels)[0] == native:
                if not cv2.imwrite(str(folder/"open-native-app.png"),pixels):
                    raise OSError("Could not write the pairing code")
                return
    raise RuntimeError("Could not verify native pairing QR")


if __name__ == "__main__":
    main()
