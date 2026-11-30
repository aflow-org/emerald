"""Port of getf.m: optional field with default."""


def getf(structure, field, default):
    """Return structure[field] if the structure has a 'fg' entry, else default.

    Literal port: MATLAB tests isfield(structure, 'fg') whatever `field` is.
    `structure` is a dict (layer data entry).
    """
    if 'fg' in structure:
        return structure[field]
    return default
