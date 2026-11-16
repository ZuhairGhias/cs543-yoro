from .types import OCRResult, WordCrop


def recognize_crop(crop: WordCrop) -> OCRResult:
    # TODO(Youngdae): Connect pretrained attention-based OCR. Return
    # text and confidence when available. Check for the decoder features
    # used to generate training targets in YORO section 3.3.1.
    raise NotImplementedError("Connect the OCR model.")
