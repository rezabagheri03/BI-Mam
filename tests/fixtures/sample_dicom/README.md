# Sample DICOM Fixtures

This directory should contain sample DICOM files for testing.
Place `.dcm` files here to enable DICOM-dependent tests.

For generating synthetic test DICOMs, use:

```python
import pydicom
import numpy as np
from pydicom.dataset import Dataset, FileDataset

def create_test_dicom(path, view="CC", laterality="R", pixel_spacing=(0.085, 0.085)):
    ds = Dataset()
    ds.PatientName = "TestPatient"
    ds.PatientID = "TEST001"
    ds.Modality = "MG"
    ds.ViewPosition = view
    ds.ImageLaterality = laterality
    ds.PixelSpacing = [str(pixel_spacing[0]), str(pixel_spacing[1])]
    ds.Rows = 512
    ds.Columns = 512
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.PixelRepresentation = 0
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    ds.SOPInstanceUID = pydicom.uid.generate_uid()
    arr = np.random.randint(0, 4096, (512, 512), dtype=np.uint16)
    ds.PixelData = arr.tobytes()
    ds.save_as(path)

# Generate test files
create_test_dicom("tests/fixtures/sample_dicom/test_cc_right.dcm", view="CC", laterality="R")
create_test_dicom("tests/fixtures/sample_dicom/test_mlo_right.dcm", view="MLO", laterality="R")
create_test_dicom("tests/fixtures/sample_dicom/test_cc_left.dcm", view="CC", laterality="L")
create_test_dicom("tests/fixtures/sample_dicom/test_mlo_left.dcm", view="MLO", laterality="L")
```
