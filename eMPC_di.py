import numpy as np

# Load matrices by parsing the MATLAB file to keep directory portable
import os


class MatrixLoadError(Exception):
    """Exception raised when there is an error loading the required matrices."""
    pass


def _extract_block(text, var_name):
    start_token = var_name + '='
    start_idx = text.find(start_token)
    if start_idx == -1:
        raise MatrixLoadError(f"Variable '{var_name}' not found in eMPC_di.m")
    # find opening '[' after '='
    bracket_start = text.find('[', start_idx)
    if bracket_start == -1:
        raise MatrixLoadError(f"Opening '[' not found for variable '{var_name}'")
    # find matching '];' from bracket_start
    bracket_end = text.find('];', bracket_start)
    if bracket_end == -1:
        raise MatrixLoadError(f"Closing '];' not found for variable '{var_name}'")
    return text[bracket_start + 1:bracket_end]


def _parse_matrix(block):
    rows = []
    for raw_row in block.strip().split(';'):
        s = raw_row.strip()
        if not s:
            continue
        # Normalize whitespace and commas
        s = s.replace(',', ' ')
        nums = [float(tok) for tok in s.split()]
        rows.append(nums)
    # Handle vectors (single column) and ensure 2D array
    max_len = max(len(r) for r in rows)
    for r in rows:
        if len(r) != max_len:
            raise MatrixLoadError("Inconsistent row lengths while parsing matrix")
    return np.array(rows, dtype=np.float64)


def load_matrices():
    """
    Load constant matrices by parsing them from the MATLAB file 'eMPC_di.m'.
    """
    global H, ni, fF, fg, tH, tF, tg
    try:
        this_dir = os.path.dirname(os.path.abspath(__file__))
        # Optional configurable MATLAB file via empc_app_config.MPC_M_FILE_PATH
        try:
            import empc_app_config as _appcfg
        except Exception:
            _appcfg = None
        preferred_m_path = None
        if _appcfg is not None and hasattr(_appcfg, 'MPC_M_FILE_PATH') and _appcfg.MPC_M_FILE_PATH:
            preferred = _appcfg.MPC_M_FILE_PATH
            preferred_m_path = preferred if os.path.isabs(preferred) else os.path.join(this_dir, preferred)
        if preferred_m_path and os.path.exists(preferred_m_path):
            m_path = preferred_m_path
        else:
            robust_path = os.path.join(this_dir, 'RMPC_eMPC_di.m')
            nominal_path = os.path.join(this_dir, 'eMPC_di.m')
            m_path = robust_path if os.path.exists(robust_path) else nominal_path
        with open(m_path, 'r', encoding='utf-8') as f:
            text = f.read()

        H = _parse_matrix(_extract_block(text, 'H'))
        ni_mat = _parse_matrix(_extract_block(text, 'ni'))
        fF = _parse_matrix(_extract_block(text, 'fF'))
        fg_mat = _parse_matrix(_extract_block(text, 'fg'))
        tH = _parse_matrix(_extract_block(text, 'tH'))
        tF = _parse_matrix(_extract_block(text, 'tF'))
        tg_mat = _parse_matrix(_extract_block(text, 'tg'))

        # Flatten vectors
        ni = ni_mat.flatten().astype(int)
        fg = fg_mat.flatten()
        tg = tg_mat.flatten()

        # Basic validations
        if H.shape[1] != 3:
            raise MatrixLoadError(f"H must have 3 columns, got {H.shape}")
        if fF.shape[1] != 2:
            raise MatrixLoadError(f"fF must have 2 columns, got {fF.shape}")
        if tH.shape[1] != 2:
            raise MatrixLoadError(f"tH must have 2 columns, got {tH.shape}")
        if tF.shape[1] != 2:
            raise MatrixLoadError(f"tF must have 2 columns, got {tF.shape}")
    except OSError as e:
        raise MatrixLoadError(f"Error reading MPC definition file: {str(e)}")


# Initialize matrices at import
load_matrices()


def eMPC_di(x):
    """
    Evaluate function "primal" with tiebreak "obj".

    Args:
        x: array-like of shape (2,)

    Returns:
        (z, i): z is np.ndarray shape (1,) and i is region index (int).
                If no solution is found, returns (np.array([np.nan]), 0).
    """
    try:
        x = np.asarray(x, dtype=np.float64).flatten()
        if x.size != 2:
            raise ValueError('The input vector must have 2 elements.')
        if np.any(np.isnan(x)) or np.any(np.isinf(x)):
            raise ValueError('Input vector contains NaN or infinite values.')

        nx = 2
        nz = 1
        xh = np.append(x, -1)
        tb = []

        for i in range(len(ni) - 1):
            try:
                H_slice = H[ni[i] - 1:ni[i + 1] - 1, :]
                if np.all(H_slice @ xh <= 1e-08):
                    tv = tF[i, :] @ x + tg[i]
                    tv = tv + x @ tH[i * nx:(i + 1) * nx, :] @ x
                    if np.isnan(tv) or np.isinf(tv):
                        continue
                    tb.append([i + 1, float(tv)])
            except IndexError as e:
                raise MatrixLoadError(f"Matrix dimension mismatch in iteration {i}: {str(e)}")

        tb = np.array(tb) if tb else np.array([])
        if tb.size > 0:
            j = np.argmin(tb[:, 1])
            i = int(tb[j, 0])
            try:
                z = fF[(i - 1) * nz:i * nz, :] @ x + fg[(i - 1) * nz:i * nz]
                if np.any(np.isnan(z)) or np.any(np.isinf(z)):
                    return np.array([np.nan]), 0
                return z, i
            except IndexError as e:
                raise MatrixLoadError(f"Matrix dimension mismatch in final calculation: {str(e)}")

        return np.array([np.nan]), 0
    except Exception:
        raise


