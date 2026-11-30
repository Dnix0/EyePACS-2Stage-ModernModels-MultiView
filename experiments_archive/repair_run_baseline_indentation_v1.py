from pathlib import Path
import re, shutil, py_compile

root = Path(__file__).resolve().parent
path = root / 'scripts' / 'train' / 'run_baseline.py'
if not path.exists():
    raise FileNotFoundError(path)

backup = path.with_suffix(path.suffix + '.indentation_error_backup')
if not backup.exists():
    shutil.copy2(path, backup)

text = path.read_text(encoding='utf-8')

# Remove the malformed policy block previously inserted after parse_args.
text = re.sub(
    r"\n[ \t]*# MODERN5_NUMERICAL_POLICY_V1\n"
    r"[ \t]*# Avoid non-deterministic memory-efficient attention for the two affected families\.\n"
    r"[ \t]*if args\.model in \{'deit3_base_384', 'maxvit_tiny_384'\} and torch\.cuda\.is_available\(\):\n"
    r"[ \t]*torch\.backends\.cuda\.enable_flash_sdp\(False\)\n"
    r"[ \t]*torch\.backends\.cuda\.enable_mem_efficient_sdp\(False\)\n"
    r"[ \t]*torch\.backends\.cuda\.enable_math_sdp\(True\)\n?",
    "\n",
    text,
    count=1,
)

# Add a top-level helper before main, using valid fixed indentation.
helper = '''\ndef _apply_modern5_numerical_policy(model_name: str) -> None:\n    # MODERN5_NUMERICAL_POLICY_V1_FIXED\n    if model_name in {"deit3_base_384", "maxvit_tiny_384"} and torch.cuda.is_available():\n        torch.backends.cuda.enable_flash_sdp(False)\n        torch.backends.cuda.enable_mem_efficient_sdp(False)\n        torch.backends.cuda.enable_math_sdp(True)\n\n'''
if 'MODERN5_NUMERICAL_POLICY_V1_FIXED' not in text:
    main_match = re.search(r'(?m)^def main\(\):', text)
    if not main_match:
        raise RuntimeError('def main(): not found')
    text = text[:main_match.start()] + helper + text[main_match.start():]

# Insert helper call with exactly the same indentation as the parse_args line.
if '_apply_modern5_numerical_policy(args.model)' not in text:
    match = re.search(r'(?m)^(?P<indent>[ \t]*)args\s*=\s*p\.parse_args\(\)(?P<tail>[^\n]*)$', text)
    if not match:
        raise RuntimeError('parse_args line not found')
    line = match.group(0)
    indent = match.group('indent')
    replacement = line + '\n' + indent + '_apply_modern5_numerical_policy(args.model)'
    text = text[:match.start()] + replacement + text[match.end():]

path.write_text(text, encoding='utf-8')
py_compile.compile(str(path), doraise=True)
print('REPAIR PASS')
print(path)
print(backup)
