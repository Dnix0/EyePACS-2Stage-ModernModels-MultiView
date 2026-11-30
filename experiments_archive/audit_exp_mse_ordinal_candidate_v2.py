from __future__ import annotations
from pathlib import Path
import hashlib, json, os, shutil, sys, traceback, urllib.request, zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis_exp_mse_ordinal_candidate_v2'
OUT.mkdir(exist_ok=True)
REPORT = OUT / 'EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V2.json'
VENDOR = ROOT / 'vendor_ordinal_dr_grading'
ZIP_PATH = OUT / 'Ordinal-DR-Grading-main.zip'
URL = 'https://codeload.github.com/Trustworthy-AI-UU-NKI/Ordinal-DR-Grading/zip/refs/heads/main'
REPO = 'https://github.com/Trustworthy-AI-UU-NKI/Ordinal-DR-Grading'

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def download(url: str, dest: Path):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=180) as r, dest.open('wb') as f:
        shutil.copyfileobj(r, f)

def main():
    rep = {
        'protocol': 'EXP_MSE_ORDINAL_CANDIDATE_AUDIT_V2_NO_GIT',
        'decision': 'FAIL',
        'repository': REPO,
        'download_url': URL,
        'git_required': False,
        'internal_access': False,
        'external_access': False,
        'hyperparameter_search': False,
    }
    try:
        if VENDOR.exists():
            shutil.rmtree(VENDOR)
        if ZIP_PATH.exists():
            ZIP_PATH.unlink()
        download(URL, ZIP_PATH)
        rep['download_zip_sha256'] = sha256(ZIP_PATH)
        with zipfile.ZipFile(ZIP_PATH, 'r') as z:
            z.extractall(OUT)
        src = OUT / 'Ordinal-DR-Grading-main'
        if not src.exists():
            raise RuntimeError('Downloaded archive did not contain Ordinal-DR-Grading-main')
        shutil.copytree(src, VENDOR)
        losses = VENDOR / 'OrdinalDRGrading' / 'utils' / 'losses.py'
        if not losses.exists():
            matches = list(VENDOR.rglob('losses.py'))
            if not matches:
                raise FileNotFoundError('Official losses.py was not found')
            losses = matches[0]
        text = losses.read_text(encoding='utf-8', errors='replace')
        low = text.lower()
        rep['official_loss_file'] = str(losses.relative_to(ROOT))
        rep['official_loss_sha256'] = sha256(losses)
        rep['contains_exp_mse_token'] = ('exp_mse' in low or 'expmse' in low)
        rep['contains_softmax'] = 'softmax' in low
        rep['contains_mse'] = ('mse' in low or 'mean_squared' in low)
        # Search configs and scripts for lambda/default usage without guessing values.
        candidates = []
        for p in VENDOR.rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.py','.yaml','.yml','.json','.toml','.md'}:
                try:
                    t = p.read_text(encoding='utf-8', errors='ignore')
                except Exception:
                    continue
                if 'exp_MSE' in t or 'exp_mse' in t.lower() or 'lamda' in t.lower():
                    candidates.append({
                        'path': str(p.relative_to(ROOT)),
                        'sha256': sha256(p),
                        'matching_lines': [line.strip() for line in t.splitlines() if ('exp_mse' in line.lower() or 'lamda' in line.lower())][:30]
                    })
        rep['relevant_official_files'] = candidates
        readme = VENDOR / 'README.md'
        if readme.exists():
            rep['readme_sha256'] = sha256(readme)
        manifest = ROOT / 'data' / 'manifests' / 'manifest_patient_splits_cached384_exact_png_2stage_v1.csv'
        runner = ROOT / 'run_maxvit_joint_3state_aux_s42_b8w4_v1.py'
        rep['local_prerequisites'] = {
            'manifest_exists': manifest.exists(),
            'manifest_sha256': sha256(manifest) if manifest.exists() else None,
            'maxvit_runner_exists': runner.exists(),
            'maxvit_runner_sha256': sha256(runner) if runner.exists() else None,
        }
        blockers = []
        if not rep['contains_exp_mse_token']:
            blockers.append('Official losses.py does not contain exp_MSE token')
        if not manifest.exists():
            blockers.append('Official manifest missing')
        if not runner.exists():
            blockers.append('MaxViT joint 3-state auxiliary runner missing')
        rep['blockers'] = blockers
        rep['decision'] = 'PASS_TO_LOCK_OFFICIAL_EXP_MSE_DEFAULT' if not blockers else 'REVIEW_BLOCKERS'
        rep['note'] = 'Repository downloaded as an official GitHub source archive; Git CLI is not required. No loss value or lambda was inferred.'
    except Exception as e:
        rep['fatal_error'] = repr(e)
        rep['traceback'] = traceback.format_exc()
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    print('OUTPUT=', OUT)
    if rep['decision'] == 'FAIL':
        sys.exit(1)

if __name__ == '__main__':
    main()
