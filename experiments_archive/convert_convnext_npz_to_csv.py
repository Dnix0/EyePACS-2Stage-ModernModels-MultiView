import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

PREFERRED_KEYS = [
    'image', 'image_name', 'filename', 'path',
    'patient_id', 'eye', 'dr_grade', 'grade',
    'y_true', 'label', 'target',
    'probability', 'prob', 'probs', 'y_prob', 'score', 'logit',
    'prediction', 'pred', 'y_pred'
]

def normalize_array(key, value):
    arr = np.asarray(value)
    if arr.ndim == 0:
        return None, {'key': key, 'shape': list(arr.shape), 'status': 'scalar_skipped'}
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        return None, {'key': key, 'shape': list(arr.shape), 'status': 'multidimensional_skipped'}
    if arr.dtype.kind in {'S', 'U', 'O'}:
        arr = arr.astype(str)
    return arr, {'key': key, 'shape': list(arr.shape), 'dtype': str(arr.dtype), 'status': 'included'}

def convert(input_npz, output_csv, metadata_json=None):
    input_path = Path(input_npz).resolve()
    output_path = Path(output_csv).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f'NPZ not found: {input_path}')

    with np.load(input_path, allow_pickle=True) as data:
        arrays = {}
        audit = []
        for key in data.files:
            arr, item = normalize_array(key, data[key])
            audit.append(item)
            if arr is not None:
                arrays[key] = arr

    if not arrays:
        raise RuntimeError('No one-dimensional arrays were found in the NPZ.')

    lengths = {}
    for key, arr in arrays.items():
        lengths.setdefault(len(arr), []).append(key)
    target_length = max(lengths, key=lambda n: (len(lengths[n]), n))
    included = {key: arr for key, arr in arrays.items() if len(arr) == target_length}
    excluded = {key: len(arr) for key, arr in arrays.items() if len(arr) != target_length}

    ordered = [key for key in PREFERRED_KEYS if key in included]
    ordered += [key for key in included if key not in ordered]
    frame = pd.DataFrame({key: included[key] for key in ordered})

    if frame.empty:
        raise RuntimeError('Converted table is empty.')
    if frame.isna().all(axis=0).any():
        bad = frame.columns[frame.isna().all(axis=0)].tolist()
        raise RuntimeError(f'All-empty columns detected: {bad}')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding='utf-8-sig')

    meta_path = Path(metadata_json).resolve() if metadata_json else output_path.with_suffix('.conversion.json')
    metadata = {
        'input_npz': str(input_path),
        'output_csv': str(output_path),
        'rows': int(len(frame)),
        'columns': ordered,
        'npz_keys': [item['key'] for item in audit],
        'array_audit': audit,
        'excluded_length_mismatch': excluded
    }
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'[PASS] {input_path.name} -> {output_path.name}')
    print(f'Rows: {len(frame)}')
    print(f'Columns: {ordered}')
    print(f'Metadata: {meta_path.name}')

def main():
    parser = argparse.ArgumentParser(description='Convert ConvNeXt validation prediction NPZ to uploadable CSV.')
    parser.add_argument('input_npz')
    parser.add_argument('output_csv')
    parser.add_argument('--metadata-json', default=None)
    args = parser.parse_args()
    convert(args.input_npz, args.output_csv, args.metadata_json)

if __name__ == '__main__':
    main()
