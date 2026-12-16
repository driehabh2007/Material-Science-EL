"""Validation for measured-sample CSV uploads used by the dashboard."""

import numpy as np
import pandas as pd

UPLOAD_COLUMNS = ['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um', 'RD_pct']
PROCESS_COLUMNS = ['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um']


class UploadValidationError(ValueError):
    """Raised when a measured-sample table cannot be safely compared."""


def validate_measured_frame(measured):
    """Return a numeric copy of a valid measured-sample table.

    Extra columns are preserved for display/export, but only required model
    fields are converted and validated.
    """
    missing = [column for column in UPLOAD_COLUMNS if column not in measured.columns]
    if missing:
        raise UploadValidationError('Missing required columns: ' + ', '.join(missing))
    if measured.empty:
        raise UploadValidationError('The uploaded CSV has no rows.')

    sample = measured.copy()
    for column in UPLOAD_COLUMNS:
        sample[column] = pd.to_numeric(sample[column], errors='coerce')

    try:
        finite_values = np.isfinite(sample[UPLOAD_COLUMNS].to_numpy(dtype=float)).all()
    except (TypeError, ValueError):
        finite_values = False
    if not finite_values:
        raise UploadValidationError('Required fields must be finite numeric values; process parameters must be greater than zero.')
    if (sample[PROCESS_COLUMNS] <= 0).any().any():
        raise UploadValidationError('Required fields must be finite numeric values; process parameters must be greater than zero.')
    if not sample.RD_pct.between(0, 100).all():
        raise UploadValidationError('Measured RD_pct values must be between 0 and 100.')
    return sample
