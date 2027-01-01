# Auto-generated from gemma_26b_react_ab.ipynb by build_kaggle_runfiles.py. Do not edit by hand.
# Exec'd from a Kaggle cell with: exec(open(this_file).read(), globals())

"""Serve Qwen2.5-Coder-32B-Instruct on Kaggle 2xT4 with llama.cpp. Replaces the starter's vLLM cell.
Needs Internet ON (clones llama.cpp, downloads the GGUF from Hugging Face).

This is the higher-capacity arm of the ReAct study. The 26B baseline is an MoE with only ~4B
params active per token; this is a 32B *dense* model (all params active on every token). The
question: does the extra active capacity convert ReAct's written reasoning into resolved tasks
where the small MoE could not? Everything else in the harness is held identical.

Why llama.cpp: an fp16 32B (~64 GB) will not fit on 2xT4, and Transformers + bitsandbytes is
slow. A ~4-bit GGUF (IQ4_XS, ~17.5 GB) splits across the two T4s and leaves room for the KV
cache. Qwen2.5 uses full (not sliding-window) attention, so KV grows with context length; CTX
is set to what fits beside the weights on 32 GB (see below).

Layout: llama-server on 8001, a small proxy on 8000 that the harness talks to. The proxy
 1. drops request fields the server does not use,
 2. strips earlier `reasoning_content`/`thinking` from the history,
 3. logs every request and response, tagged with the current task id, to
    /kaggle/working/traces_<ARM>.jsonl, for eval/trace_metrics.py and eval/export_rollouts.py."""
import os, re, json, glob, time, shutil, subprocess
from pathlib import Path
import requests as _rq

GGUF_REPO = 'bartowski/Qwen2.5-Coder-32B-Instruct-GGUF'   # 32B dense; IQ4_XS ~17.5 GB, fits across 2xT4
GGUF_QUANT = 'IQ4_XS'
CTX = 32768                  # 32K: the most that fits beside ~17.5 GB of dense weights on 2xT4 with
                             # f16 KV (Qwen2.5 uses full attention: ~0.26 GB KV per 1K tokens over 64
                             # layers). Well above the harness compaction target (~14K); a pathological
                             # tool output could still overflow one request, so compare.py reports the
                             # per-arm count of non-200s to check that did not fall unevenly on react.
                             # (The 26B arm could afford 64K only because Gemma's sliding-window
                             # attention makes its KV nearly free; this dense model cannot.)
LLAMA_DIR = Path('/tmp/llama.cpp')
MODEL_DIR = Path('/tmp/gguf_qwen')     # /kaggle/working is capped at 20 GB; /tmp is larger
TRACE_PATH = WORKING_DIR / f'traces_{ARM}.jsonl'
TASK_TAG = Path('/tmp/current_task')   # the evaluation cell writes the task id here
INFERENCE_API_KEY = os.environ.get('LOCAL_API_KEY', 'EMPTY')
os.environ.pop('TRANSFORMERS_OFFLINE', None)
os.environ.pop('HF_HUB_OFFLINE', None)

def sh(cmd, **kw):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd))
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)

# 1) build llama-server for the T4 (compute capability 7.5); ~10-15 min, cached across runs
server_bin = LLAMA_DIR / 'build' / 'bin' / 'llama-server'
if not server_bin.exists():
    if not LLAMA_DIR.exists():
        sh(['git', 'clone', '--depth', '1', 'https://github.com/ggml-org/llama.cpp', str(LLAMA_DIR)])
    # CMake's FindCUDAToolkit needs libcuda.so to create the CUDA::cuda_driver target, but the Kaggle
    # build host ships only the stub under .../stubs. Symlink it where the linker looks (build-time only;
    # the real driver is used at run time) and point cmake at the stubs dir.
    # CMake's FindCUDAToolkit needs an unversioned libcuda.so to create CUDA::cuda_driver. Kaggle ships the
    # real driver as libcuda.so.1 (and no toolkit stub), so make an unversioned symlink in a dir we control
    # and point cmake's library search at it.
    cuda_link_dir = '/tmp/cuda_link'
    os.makedirs(cuda_link_dir, exist_ok=True)
    cands = sorted(set(
        glob.glob('/usr/local/cuda*/lib64/stubs/libcuda.so')
        + glob.glob('/usr/local/cuda*/targets/*/lib/stubs/libcuda.so')
        + glob.glob('/usr/lib/x86_64-linux-gnu/libcuda.so*')
        + glob.glob('/usr/lib64/libcuda.so*')
        + glob.glob('/usr/local/nvidia/lib64/libcuda.so*')), key=len)
    print('libcuda candidates:', cands or 'NONE FOUND')
    cuda_lib_flag = []
    if cands:
        link = os.path.join(cuda_link_dir, 'libcuda.so')
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(cands[0], link)
        cuda_lib_flag = [f'-DCMAKE_LIBRARY_PATH={cuda_link_dir}']
    shutil.rmtree(LLAMA_DIR / 'build', ignore_errors=True)   # drop any stale/failed CMake cache
    sh(['cmake', '-S', str(LLAMA_DIR), '-B', str(LLAMA_DIR / 'build'), '-DGGML_CUDA=ON',
        '-DCMAKE_CUDA_ARCHITECTURES=75', '-DLLAMA_CURL=OFF', '-DBUILD_SHARED_LIBS=OFF',
        '-DCMAKE_BUILD_TYPE=Release', *cuda_lib_flag])
    sh(['cmake', '--build', str(LLAMA_DIR / 'build'), '-j', str(os.cpu_count() or 4),
        '--target', 'llama-server'])
assert server_bin.exists(), 'llama-server build failed; see the output above'

# 2) download the 4-bit GGUF (text weights only; no vision projector needed)
from huggingface_hub import snapshot_download
snapshot_download(GGUF_REPO, allow_patterns=[f'*{GGUF_QUANT}*.gguf'], local_dir=str(MODEL_DIR))
ggufs = sorted(p for p in MODEL_DIR.rglob(f'*{GGUF_QUANT}*.gguf') if 'mmproj' not in p.name)
assert ggufs, f'no {GGUF_QUANT} GGUF found in {GGUF_REPO}'
GGUF = ggufs[0]   # first shard if the file is split; llama.cpp finds the rest
print('model:', GGUF, f'{sum(p.stat().st_size for p in ggufs) / 1e9:.1f} GB')

# 3) proxy: field filter + reasoning strip + task-tagged trace log
Path('/tmp/proxy.py').write_text('''
import json, time, httpx
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, Response
UP = "http://127.0.0.1:8001"
KEEP = {"model", "messages", "tools", "tool_choice", "stream", "max_tokens", "temperature", "top_p", "seed"}
TRACE = open("%s", "a", buffering=1)
TAG = Path("%s")
app = FastAPI()

def task():
    try:
        return TAG.read_text().strip()
    except OSError:
        return None

@app.get("/health")
async def health():
    async with httpx.AsyncClient() as c:
        r = await c.get(UP + "/health")
    return Response(r.content, r.status_code)

@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    if "max_completion_tokens" in body and "max_tokens" not in body:
        body["max_tokens"] = body["max_completion_tokens"]
    dropped = sorted(k for k in body if k not in KEEP)
    for k in dropped:
        body.pop(k)
    for m in body.get("messages", []):
        m.pop("reasoning_content", None)
        m.pop("thinking", None)
    rec = {"t": time.time(), "task": task(), "dropped": dropped, "request": body}
    client = httpx.AsyncClient(timeout=None)
    up = await client.send(client.build_request("POST", UP + "/v1/chat/completions", json=body), stream=True)
    if up.status_code != 200 or not body.get("stream"):
        content = await up.aread()
        await up.aclose(); await client.aclose()
        rec.update(status=up.status_code, response=content.decode("utf-8", "replace"))
        TRACE.write(json.dumps(rec) + "\\n")
        return Response(content, up.status_code, media_type="application/json")
    async def gen():
        chunks = []
        try:
            async for chunk in up.aiter_raw():
                chunks.append(chunk)
                yield chunk
        finally:
            await up.aclose(); await client.aclose()
            rec.update(status=200, response=b"".join(chunks).decode("utf-8", "replace"))
            TRACE.write(json.dumps(rec) + "\\n")
    return StreamingResponse(gen(), media_type="text/event-stream")
''' % (TRACE_PATH, TASK_TAG))

def detached(cmd, log):
    return subprocess.Popen(cmd, stdout=open(log, 'w'), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, cwd='/tmp')

def wait_health(url, proc, limit=360):
    for _ in range(limit):
        if proc.poll() is not None:
            return False
        try:
            if _rq.get(url, timeout=5).ok:
                return True
        except Exception:
            pass
        time.sleep(5)
    return False

for p in globals().get('_served', []):
    p.terminate()
srv = detached([str(server_bin), '-m', str(GGUF), '--host', '127.0.0.1', '--port', '8001',
                '-ngl', '999', '--split-mode', 'layer', '-c', str(CTX), '--parallel', '1',
                '--jinja',                                # Qwen2.5-Coder: no native thinking to disable
                '--temp', '0.2'], '/tmp/llama_server.log')
assert wait_health('http://127.0.0.1:8001/health', srv), open('/tmp/llama_server.log').read()[-4000:]
proxy = detached(['python3', '-m', 'uvicorn', 'proxy:app', '--host', '127.0.0.1', '--port', '8000'],
                 '/tmp/proxy_server.log')
assert wait_health('http://127.0.0.1:8000/health', proxy, 60), open('/tmp/proxy_server.log').read()[-3000:]
_served = [srv, proxy]

# 4) smoke test: one real tool call through the proxy
TASK_TAG.write_text('smoke_test')
_body = {'model': MODEL_NAME, 'max_tokens': 200,
         'messages': [{'role': 'user', 'content': 'List the files in the current directory using the run_command tool.'}],
         'tools': [{'type': 'function', 'function': {'name': 'run_command', 'description': 'Run a shell command',
                    'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}}, 'required': ['command']}}}]}
t0 = time.time()
_r = _rq.post('http://127.0.0.1:8000/v1/chat/completions', json=_body, timeout=900)
assert _r.status_code == 200 and '"run_command"' in _r.text, _r.text[:1000]
print(f'tool-call smoke test PASSED in {time.time() - t0:.0f}s:', _r.text[:300])
TASK_MINUTES = 20.0      # per-task wall clock on T4, same in both arms; 28 calls usually binds first
SLOW_HW = True           # the evaluation cell uses TASK_MINUTES when SLOW_HW is set

# 5) model registry for Google ADK: the agent's model name -> the proxy on port 8000
try:
    from adk_submission import TransformersConfig, TransformersServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
    adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    # never started: used only to build the registry for a server that is already running on 8000
    server_instance = TransformersServer(TransformersConfig(model=str(GGUF), port=8000, host='127.0.0.1'))
    models = server_instance.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/',
                                                   api_key=INFERENCE_API_KEY)
except Exception as e:
    print('registry via adk_submission failed, using LiteLlm directly:', str(e)[:300])
    from google.adk.models.lite_llm import LiteLlm
    adapters = None
    models = {MODEL_NAME: LiteLlm(model=f'openai/{MODEL_NAME}', api_base='http://127.0.0.1:8000/v1',
                                  api_key=INFERENCE_API_KEY)}
print('registry:', models)
