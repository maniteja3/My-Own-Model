# HELIOS AI

HELIOS AI is an educational language-model project. It starts with a small
Transformer trained from random weights so its tokenizer, architecture, and
training process can be studied directly. It is not intended to match the
capabilities of ChatGPT or Gemini.

This workspace contains the Step 1 development environment and the Step 2
project skeleton. Step 3 adds a small dataset preparation pipeline, and Step 4
adds a character-level tokenizer. Step 5 adds the initial Transformer model;
Step 6 adds training and checkpointing. Step 7 adds a standalone inference
engine with configurable sampling. Step 8 adds supervised instruction
fine-tuning and held-out evaluation. Step 9 adds measured model optimizations.
Step 10 adds PostgreSQL-backed conversation history and user-scoped memories.
Step 12 adds an authenticated `/chat` endpoint that answers supported
country-capital questions from sourced local data and otherwise uses the local
instruction-tuned checkpoint with bounded conversation/memory context.

## Windows development setup

Use Python 3.12 and run these commands from the project root in PowerShell:

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-torch-cpu.txt
python .\environment_check.py
git --version
code --version
```

If PowerShell blocks virtual-environment activation, allow it for the current
PowerShell process only, then activate:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

You can also run the environment check without activating the environment:

```powershell
.\.venv\Scripts\python.exe .\environment_check.py
```

The environment check should finish with `Environment check passed.` It
reports package versions, checks a small CPU tensor calculation, and reports
whether CUDA is available. The default PyTorch dependency is CPU-only, so a
CUDA-unavailable result is expected and does not indicate an installation
problem.

## Prepare and inspect the starter dataset

The starter text is Project Gutenberg's **Alice's Adventures in Wonderland**
(eBook 11). It is small enough for local experiments and comes with the
source's train/validation/test boundaries replaced here by deterministic
paragraph-order splits (80%/10%/10%). Project Gutenberg identifies this work
as public domain in the USA; its text asks readers elsewhere to check local
law. See [data/SOURCES.md](data/SOURCES.md) and retain the attribution.

Run these commands from the project root:

```powershell
python .\data\prepare_dataset.py
python .\data\inspect_dataset.py
```

The preparation script downloads the source to `data/raw/`, removes the
Project Gutenberg license header/footer from the book text, normalizes Unicode
and whitespace, removes duplicate paragraphs, and writes `train.txt`,
`validation.txt`, `test.txt`, and `dataset_info.json` to `data/processed/`.
These downloaded and generated data files are excluded from Git.

To process a local copy instead, pass `--source-file "C:\path\to\book.txt"`.
To refresh the default download, pass `--force-download`. The source must
contain Project Gutenberg start and end markers.

## Prepare a multilingual training corpus

The first multilingual-training milestone uses Tatoeba's **Detailed
Sentences** export. It is licensed CC BY 2.0 FR and includes contributor
usernames; keep `attributions.jsonl` with the generated dataset. Download the
archive from <https://tatoeba.org/en/downloads> to `data/raw/`.

From the project root, run:

```powershell
New-Item -ItemType Directory -Force .\data\raw | Out-Null
curl.exe -fL `
    "https://downloads.tatoeba.org/exports/sentences_detailed.tar.bz2" `
    -o .\data\raw\sentences_detailed.tar.bz2
python .\data\prepare_multilingual_dataset.py `
    --detailed-sentences .\data\raw\sentences_detailed.tar.bz2
python -m pytest .\tests\test_multilingual_dataset.py -q
```

The archive is about 293 MB. The script reads its `sentences_detailed.csv`
member directly, selects up to 2,000 unique sentences per target language,
creates deterministic train/validation/test splits, and writes language-tagged text to
`data/multilingual_processed/`. Its target set is English, Hindi, Spanish,
French, Arabic, Bengali, Mandarin Chinese, Portuguese, Russian, Japanese, and
Telugu. Mandarin sentences may use either simplified or traditional
characters. This step only prepares data; the current model and checkpoint
remain unchanged until the multilingual tokenizer and training stages are
completed. The small from-scratch model is not expected to become fluent in
these languages.

## Build and test the character tokenizer

Build the vocabulary from the training split only:

```powershell
python -m tokenizer.build_tokenizer
python -m pytest .\tests\test_char_tokenizer.py -q
```

The saved `tokenizer/vocab.json` contains four reserved IDs (`<pad>`, `<unk>`,
`<bos>`, and `<eos>`) followed by sorted characters from the training data.
`encode()` maps each Unicode character to an integer; unseen characters map to
`<unk>`. `decode()` reconstructs characters and leaves `<unk>` visible so
unknown input is not silently lost. Padding and boundary markers are skipped
by default when decoding.

Character tokenization is easy to inspect, but it creates long sequences and
does not treat a word as one unit. A later subword tokenizer such as BPE can
represent common groups of characters with fewer tokens and handle rare words
more efficiently.

## Transformer architecture

The small decoder-only Transformer is implemented in
`model/transformer.py`; settings are in `configs/model_config.json`. The
configured vocabulary size must match `tokenizer/vocab.json`.

Run the focused tests:

```powershell
python -m pytest .\tests\test_transformer.py -q
```

For input IDs shaped `[B, T]` (batch, sequence), token and positional
embeddings produce `[B, T, C]` (embedding width). Each of the `H` attention
heads uses width `C / H`; its lower-triangular mask prevents a position from
attending to later positions. Head outputs are concatenated back to `[B, T,
C]`, then passed through residual attention and feed-forward sublayers with
layer normalization. The output layer produces `[B, T, V]` logits, where `V`
is vocabulary size. If next-token targets shaped `[B, T]` are passed, the
model also returns cross-entropy loss.

- **Token embeddings** turn each token ID into a learned vector of width `C`.
- **Positional embeddings** add each character's location to its token vector.
- **Causal self-attention** forms queries, keys, and values; a lower-triangular
  mask blocks access to future characters.
- **Multi-head attention** runs independent attention heads, concatenates
  their outputs, and projects them back to width `C`.
- **Feed-forward network** applies a `4C` hidden layer with GELU, then maps
  back to `C` for each position.
- **Residual connections and layer normalization** stabilize information and
  gradients through each pre-normalized Transformer block.
- **Language-model output layer** maps each position to `V` next-token scores.

The starter config uses a context of 128 characters, width 64, 4 attention
heads, and 2 Transformer blocks. `dropout` is enabled during training and
automatically disabled by `model.eval()`.

## Train and generate text

Train with the small defaults in `configs/training_config.json`:

```powershell
python -m training.train
```

The script prints training and validation cross-entropy losses, saves the most
recent checkpoint to `checkpoints/helios_latest.pt`, saves the best validation
checkpoint to `checkpoints/helios_latest_best.pt`, appends metrics to
`logs/training_metrics.jsonl`, and generates a short sample beginning with
`Alice`. Checkpoint and log files are local outputs and are Git-ignored.

To continue from the latest checkpoint, increase `max_steps` and pass
`--resume`. For example:

```powershell
python -m training.train --resume --max-steps 400
```

Only `max_steps` may differ when resuming; keep the other training settings
unchanged so the saved optimizer state is used consistently. Generate more
text from a saved checkpoint with:

```powershell
python -m inference.text_generation --prompt "Alice" --max-new-tokens 200
```

The inference engine, generation settings, and CLI are in
`inference/inference_engine.py`, `inference/generation_config.py`, and
`inference/text_generation.py`. The default generation settings are in
`configs/generation_config.json`; command-line options override them. For
example, adjust sampling and report timing with:

```powershell
python -m inference.text_generation --prompt "Alice" --top-k 10 --top-p 0.9 --temperature 0.7
```

Top-k retains up to `k` next-token candidates; nucleus sampling (`top_p`)
keeps the smallest high-probability prefix. Temperature changes how sharply
the model favors higher-scoring tokens. The result reports generated-token
count, wall-clock latency, generation speed, and whether it stopped at EOS or
the length limit. The existing `python -m inference.generate` command remains
available as an alias.
The programmatic `generate_batch()` API processes equal-token-length prompts
together; it rejects mixed lengths rather than padding without an attention
mask.

**EOS limitation:** The current Step 6 training data was not marked with EOS
targets, so the saved checkpoint has not learned when to end a response.
Inference can stop correctly if it samples the tokenizer's EOS ID, but that
event is unlikely until a later training stage teaches EOS behavior. Special
padding and beginning-of-sequence IDs are excluded from generation.

Training settings are adjustable in `configs/training_config.json`. An epoch
is one pass over the training data; with the current 119,511 training
characters, batch size 16, and context 128, one approximate pass is
`119511 / (16 * 128)`, or about 58 steps. Random windows overlap, so this is
only an estimate. Batch size is sequences per update, context length is the
maximum characters in each sequence, and parameters are the learned numbers
in the model. The learning rate controls update size.
Training loss is measured on sampled training windows; validation loss is
measured separately and helps detect overfitting (training loss falling while
validation loss rises). The starter run is deliberately small and does not
produce a ChatGPT- or Gemini-level assistant.

Each JSONL metrics record contains the step, train loss, validation loss, and
elapsed time. Checkpoints save model and AdamW state along with the step and
random-number state so resuming with only a larger `max_steps` continues the
same training run.

`device: "auto"` selects CUDA only when PyTorch reports a compatible CUDA
runtime; otherwise it uses CPU. CPU training works without a dedicated GPU but
will be slower. To reduce memory use, lower `batch_size` or `block_size`;
reducing `n_embd` or `n_layer` also reduces model size. A CUDA build still
requires compatible NVIDIA hardware and drivers.

## Model optimization and benchmarking

Step 9 adds optional optimizations and a local benchmark:

```powershell
python -m evaluation.optimization_benchmark
```

The benchmark compares manual attention with PyTorch scaled-dot-product
attention (SDPA) using the same checkpoint weights, then measures CPU dynamic
int8 when run on CPU. It exercises equal-length batch generation and compares
response loss, exact match, and logits on the held-out instruction set. The
report `evaluation/optimization_benchmark.json` includes inference latency,
tokens per second, parameter and serialized-state sizes, CUDA peak memory when
applicable for the comparison process, tensor storage, and an inference-only
checkpoint size comparison.
Timings are short local microbenchmarks, not stable performance guarantees.
CPU memory is reported as model parameter/tensor storage; this script does
not claim to measure process-wide CPU peak RSS.

An inference-only checkpoint omits optimizer and RNG state, so it is smaller
and can be loaded by the existing generator:

```powershell
python -m inference.text_generation --checkpoint .\checkpoints\helios_inference.pt --prompt "Alice"
```

`configs/model_config.json` enables SDPA and leaves `tie_embeddings` off by
default. SDPA is mathematically equivalent to the manual causal attention and
may dispatch to a more efficient backend, though performance depends on the
device and sequence size. Weight tying shares the token embedding and output
projection, saving `vocab_size * n_embd` parameters. Enable
`"tie_embeddings": true` for a new model trained from scratch; do not toggle
it on for an existing untied checkpoint because its learned input/output
weights differ. Train without `--resume` and save to a separate checkpoint,
for example:

```powershell
python -m training.train --checkpoint .\checkpoints\helios_tied.pt --metrics-log .\logs\helios_tied.jsonl
```

`configs/training_config.json` supports `gradient_accumulation_steps` and
`precision`. Effective batch size is `batch_size * gradient_accumulation_steps`.
`precision: "auto"` uses FP32 on CPU, and on CUDA selects BF16 when supported
or FP16 otherwise (with gradient scaling for FP16). Explicit mixed precision
currently requires CUDA; unsupported requests fail instead of silently
falling back.

Dynamic int8 quantization is an experimental CPU-only option in
`model/optimization.py`. The installed PyTorch quantization API currently
emits an upstream deprecation warning; it is used here as a measured
experiment, not as a stable long-term deployment path. Quantization can reduce
weight storage but may make a small model slower. Compare the report's
latency and held-out metrics before adopting it.

On this CPU, one recent benchmark measured about 1,071 tokens/s with manual
attention, 1,716 tokens/s with SDPA, and 763 tokens/s with dynamic int8, with
batch size 2 and 12 new characters. SDPA response loss differed by less than
0.0000016 and exact-match remained 0/6; int8 exact-match also remained 0/6.
Dynamic int8 tensor storage was about 164 KB versus 474 KB for FP32 model
parameters. The model-only checkpoint was about 66.9% smaller than the full
training checkpoint. These values are hardware- and run-specific. Neither
variant improved task correctness, and dynamic int8 was slower in this run.

## PostgreSQL conversation history and memory

Step 10 adds PostgreSQL persistence in `api/memory_store.py` and the
idempotent initial schema in `api/migrations/001_memory.sql`. It stores
conversations, user/assistant messages, optional conversation summaries, and
editable user memories. Conversations and memories are always queried with a
`user_id` scope; messages also have a composite foreign key tying their owner
to the conversation owner. Full-text retrieval uses PostgreSQL's built-in
`simple` text-search configuration. It is lexical matching, not semantic or
vector search.

The store is not an authentication system. The API must derive `user_id` from
its authenticated server-side identity, never trust an arbitrary
user-supplied ID, and must protect the database connection string. Do not put
credentials in source control. Summary generation is deliberately injected as
a caller-provided function; this small HELIOS model is not assumed to produce
reliable summaries.

Install the driver from the active virtual environment:

```powershell
python -m pip install "psycopg[binary]>=3.2,<4"
```

Start Docker Desktop and wait for it to finish starting. Then run these
commands in PowerShell to start a local development database (choose a
different container name or port if those are already in use):

```powershell
$dbPassword = Read-Host "Choose a password for the local database"
docker run --name helios-postgres-dev -e POSTGRES_USER=helios -e "POSTGRES_PASSWORD=$dbPassword" -e POSTGRES_DB=helios -p 5432:5432 -d postgres:16
$ready = $false
for ($attempt = 0; $attempt -lt 30; $attempt++) {
    Start-Sleep -Seconds 2
    docker exec helios-postgres-dev pg_isready -U helios -d helios
    if ($LASTEXITCODE -eq 0) {
        $ready = $true
        break
    }
}
if (-not $ready) { throw "PostgreSQL did not become ready within 60 seconds." }
$env:HELIOS_DATABASE_URL = "postgresql://helios:$([uri]::EscapeDataString($dbPassword))@localhost:5432/helios"
$env:HELIOS_TEST_DATABASE_URL = $env:HELIOS_DATABASE_URL
python -m api.apply_memory_schema
```

The password is typed at the prompt, so it is never stored in the project. Use
a secret manager or environment configuration for anything shared or deployed.
The environment variables apply to the current PowerShell window. Apply the
schema after setting `HELIOS_DATABASE_URL`; the script reports success only
after PostgreSQL has accepted the schema.

Run the service tests and the PostgreSQL integration test with:

```powershell
python -m pytest .\tests\test_memory_service.py -q
```

The PostgreSQL integration case is skipped unless
`HELIOS_TEST_DATABASE_URL` is set. It exercises owner isolation, message
history, full-text lookup, memory updates, and deletion. Useful store methods
include `create_conversation`, `list_conversations`, `add_message`,
`list_messages`, `update_conversation_summary`, `save_memory`,
`list_memories`, `search_memories`, `delete_memory`, and
`delete_conversation`. `MemoryService.get_context()` combines a bounded history
with relevant saved memories for an eventual assistant/API caller.

## FastAPI backend and Keycloak authentication

Step 11 adds the HTTP application at `api/main.py`. `GET /health` is a
**liveness** check: it confirms the API process is responding but does not
connect to PostgreSQL. `GET /auth/me` requires a valid Keycloak access token
and reports its authenticated subject and HELIOS's stable internal user UUID.
That UUID is derived from the verified issuer and subject; it is not accepted
from request data.

The first database-backed routes are user-scoped conversation and message
operations:

| Method and path | Purpose |
| --- | --- |
| `POST /conversations` | Create a conversation. |
| `GET /conversations?limit=50` | List the authenticated user's conversations. |
| `GET /conversations/{conversation_id}` | Fetch one owned conversation. |
| `DELETE /conversations/{conversation_id}` | Delete an owned conversation and its messages. |
| `POST /conversations/{conversation_id}/messages` | Add a user or assistant message. |
| `GET /conversations/{conversation_id}/messages?limit=100` | Read recent message history. |
| `POST /memories` | Save an owned user's memory, optionally linked to an owned conversation. |
| `GET /memories?limit=100` | Inspect the authenticated user's saved memories. |
| `GET /memories/search?query=...&limit=5` | Search the authenticated user's memories with PostgreSQL full-text search. |
| `PUT /memories/{memory_id}` | Replace a memory's text and optional source conversation. |
| `DELETE /memories/{memory_id}` | Delete an owned memory. |
| `POST /chat` | Save a user turn, retrieve supported local facts or generate locally with bounded history/memories, and save the assistant turn. |

The request schemas reject unknown fields, so callers cannot supply `user_id`.
Limits, UUID paths, message roles, and text lengths are validated before store
calls. Missing and non-owned resources share a generic 404 response. Database
connection failures return 503, while other database errors return a generic
500; logs include the failure category and API path, not tokens or SQL values.
Memory updates replace the memory text; omitting `source_conversation_id`
clears its source link. Search is lexical PostgreSQL full-text matching, not
semantic or vector retrieval.

### Local model chat

`POST /chat` is protected by the same Keycloak bearer-token validation as the
conversation and memory routes. It loads and caches the local
`checkpoints/helios_sft_latest_best.pt` checkpoint on the first chat request.
The checkpoint, vocabulary, sampling config, and device can be overridden with
`HELIOS_MODEL_CHECKPOINT`, `HELIOS_TOKENIZER_VOCABULARY`,
`HELIOS_GENERATION_CONFIG`, and `HELIOS_MODEL_DEVICE`. Relative paths resolve
from the project root. Set these variables before starting Uvicorn; restart
the API process after changing them.

The default chat model is the small HELIOS model trained in this project, not
an external pretrained chatbot. Its character-level context is 128 characters.
The current message and `User: ...\nAssistant: ` prompt suffix must fit or the
request returns 422 without creating a conversation or saving the message.
Older history and retrieved lexical memories are included only when their
rendered prompt fits; oversized history entries retain their ending, while
memories retain their beginning. The default sampling limit comes from
`configs/generation_config.json`; a request
may optionally set `max_new_tokens` from 1 to 128.

Before model generation, `/chat` checks a small local country-capital
reference dataset for clearly phrased capital questions. A match is returned
with a Wikidata item citation and `response_source: "knowledge_base"`; the API
does not ask the small language model to invent that answer. Countries with
multiple listed capitals are excluded from this snapshot. Questions outside
the dataset continue to the model with `response_source: "model"` and are not
verified facts. The structured Wikidata data is CC0 1.0; see
[data/SOURCES.md](data/SOURCES.md).

Example PowerShell setup and request (use a valid Keycloak access token):

```powershell
$env:HELIOS_MODEL_DEVICE = "auto"
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

$body = @{
    message = "What did I ask you earlier?"
    max_new_tokens = 40
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/chat" `
    -Headers @{ Authorization = "Bearer $accessToken" } `
    -ContentType "application/json" -Body $body
```

The response includes the conversation, persisted user and assistant messages,
generated-token count, inference duration, stop reason, and response source.
If inference fails, the user message remains saved for retry/inspection, but no
assistant message is created. An empty completion returns 502. Missing or
invalid checkpoints and generation failures return explicit service errors.
This small educational model may produce incoherent or incorrect text; do not
rely on it for factual or consequential decisions.

Run the chat route tests, including the PostgreSQL persistence case when
`HELIOS_TEST_DATABASE_URL` is configured:

```powershell
.\.venv\Scripts\python.exe -m pytest .\tests\test_chat_routes.py -q
```

## Optional: chat with Gemma on your own computer

The chat screen can use Google's open Gemma model through
[Ollama](https://ollama.com) instead of the small HELIOS model. The model runs
on your computer and needs no API key. HELIOS stays the default.

Install Ollama, then download a model once:

```powershell
ollama pull gemma4:e2b-it-qat
```

In the PowerShell window where you will start the API, select the backend
(PostgreSQL and Keycloak are still required, as described above):

```powershell
$env:HELIOS_CHAT_BACKEND = "ollama"
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

To allow longer messages in the chat screen, set `VITE_MAX_INPUT_LENGTH=4000`
in `helios-frontend/.env.local` and restart the frontend.

| Variable | Default | Purpose |
| --- | --- | --- |
| `HELIOS_CHAT_BACKEND` | `helios` | `helios` or `ollama`. |
| `HELIOS_OLLAMA_MODEL` | `gemma4:e2b-it-qat` | Any downloaded Ollama model. |
| `HELIOS_OLLAMA_CONTEXT` | `8192` | Context window in tokens. |
| `HELIOS_OLLAMA_URL` | `http://127.0.0.1:11434` | Must be on this computer. |

Cloud models are rejected, so chat text and memories stay on your computer.
Country-capital questions are still answered from the local reference data.
To go back to HELIOS, remove `HELIOS_CHAT_BACKEND` and restart the API.

## React chat frontend

The React/Vite application is in `helios-frontend/`. It uses the existing
Keycloak SPA client, lists the authenticated user's conversations, loads
message history, and sends chat turns to the protected `/chat` endpoint. The
responsive UI includes a conversation sidebar, loading/error states, a compact
composer, and generation metrics. The input is capped at 100 characters by
default, which suits the character-level model context; change it with
`VITE_MAX_INPUT_LENGTH`.

Start the API in one PowerShell window, then start the frontend in another:

```powershell
Set-Location .\helios-frontend
npm ci
Copy-Item .env.example .env.local
npm run dev -- --host localhost
```

Open `http://localhost:5173`. The defaults match the local Keycloak client
(`helios-frontend`), realm (`helios`), and API. The Keycloak client must allow
the local Vite redirect URI (`http://localhost:5173/*`), web origin
(`http://localhost:5173`), post-logout redirect URI (`http://localhost:5173/`),
and issue an access token with audience `helios-api`. The API's development
CORS allowlist is `http://localhost:5173`.
To change service addresses or client settings, edit
`helios-frontend/.env.local`; Vite variables are public browser configuration,
never secrets.

Run the frontend quality checks from the frontend directory:

```powershell
npm run lint
npm run build
```

JWT validation is in `api/auth.py`. It pins the algorithm to RS256, verifies
the signature against Keycloak's JWKS, requires and checks `iss`, `aud`, `exp`,
`iat`, and `sub`, and validates that OIDC discovery returns the configured
issuer and JWKS URL. Provider metadata and signing keys use short timeouts and
cached key retrieval. HTTP is allowed only for localhost development URLs;
use HTTPS for a remote identity provider. Invalid tokens receive 401, while
unavailable or mismatched provider metadata receives 503. Tokens are never
written to logs.

The local defaults match the supplied Keycloak realm. They can be overridden
in PowerShell without changing source:

```powershell
$env:HELIOS_OIDC_ISSUER = "http://localhost:8081/realms/helios"
$env:HELIOS_OIDC_DISCOVERY_URL = "http://localhost:8081/realms/helios/.well-known/openid-configuration"
$env:HELIOS_OIDC_JWKS_URL = "http://localhost:8081/realms/helios/protocol/openid-connect/certs"
$env:HELIOS_JWT_AUDIENCE = "helios-api"
```

The API strictly requires the access token's `aud` claim to contain
`helios-api`; it does not assume Keycloak includes it. In the Keycloak `helios`
realm, open the `helios-frontend` client's dedicated scope and add an
**Audience** protocol mapper with **Included Client Audience** set to
`helios-api` and **Add to access token** enabled. This client-specific mapper
avoids relying on an optional scope being requested. Verify the resulting
**access token** has `helios-api` in `aud`; an ID token is not a substitute. Do
not share or commit access tokens.

Install the API server and HTTP test client using the project virtual
environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the health endpoint locally:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

In another PowerShell window, check the public liveness endpoint and run the
API tests:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
.\.venv\Scripts\python.exe -m pytest .\tests\test_api_health.py -q
.\.venv\Scripts\python.exe -m pytest .\tests\test_api_auth.py -q
.\.venv\Scripts\python.exe -m pytest .\tests\test_conversation_routes.py -q
.\.venv\Scripts\python.exe -m pytest .\tests\test_memory_routes.py -q
```

`/auth/me` returns 401 without a bearer token. After obtaining a Keycloak
access token from the configured login client, call it with:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/auth/me -Headers @{ Authorization = "Bearer $accessToken" }
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`
while the development server is running.

## Instruction tuning and evaluation

Step 8 fine-tunes the existing HELIOS checkpoint; it does not download or
substitute an external pretrained model. The small original train, validation,
and held-out test examples are in `data/instructions/` and are dedicated to
the public domain under CC0 1.0. They use short ASCII prompts compatible with
the existing character vocabulary. This toy dataset is for learning the SFT
mechanics, not for producing a reliable assistant.

Run supervised fine-tuning from the latest Step 6 checkpoint:

```powershell
python -m training.instruction_sft
```

The trainer formats each sample as `User: ...` followed by `Assistant: ...`,
adds an EOS target, and calculates cross-entropy only for response and EOS
tokens. Prompt and padding positions are ignored. The validation file is used
to log response loss and select the best checkpoint; the test file is not
read during training. Outputs are:

- `checkpoints/helios_sft_latest.pt` and `checkpoints/helios_sft_latest_best.pt`
- `logs/sft_metrics.jsonl`

The small default is 50 optimizer steps. For a short smoke run, use
`python -m training.instruction_sft --max-steps 2`. Adjust
`configs/sft_config.json` to change batch size, learning rate, steps, and
device.

Compare the base checkpoint with the SFT checkpoint on held-out examples:

```powershell
python -m evaluation.instruction_evaluation
```

The report `evaluation/instruction_eval_report.json` includes response-only
loss and perplexity, greedy exact-match accuracy, per-example predictions,
inference latency and tokens per second, training duration, and a possible
overfitting signal based on train versus validation loss. The evaluator
compares rather than assumes the tuned model is better. Exact match on six
simple test cases is not a broad capability measure. This evaluation cannot
establish factual accuracy or reliably detect hallucinations; review the
predictions and treat unsupported or incorrect output as a risk. A larger
licensed benchmark and human review are needed before making quality claims.
The Step 6 base checkpoint does not record its original training duration, so
the report leaves that base-model value unavailable rather than estimating it.
To generate using the SFT checkpoint, pass
`--checkpoint .\checkpoints\helios_sft_latest.pt` to
`python -m inference.text_generation`.

### Why data quality matters

The model learns patterns present in its training text, including spelling,
formatting, repetition, and factual errors. Empty or duplicated text wastes
training steps, inconsistent normalization makes tokenization less useful,
and mixing validation/test text into training makes evaluation misleading.
The script preserves source order while splitting, so the three splits do not
randomly interleave neighboring paragraphs.

Python, VS Code, and Git should be installed from their official sources. The
Python launcher command `py -3.12 --version` confirms that Python 3.12 is
available to this project.

## Project directories

| Path | Responsibility |
| --- | --- |
| `data/raw/` | Original downloaded or user-provided datasets. |
| `data/processed/` | Cleaned and split datasets ready for training. |
| `data/instructions/` | Original CC0 instruction-tuning train/validation/test examples. |
| `tokenizer/` | Character-level tokenizer code and saved vocabulary. |
| `model/` | HELIOS Transformer architecture and model configuration support. |
| `training/` | Training loop, checkpoints/resume logic, and metric logging code. |
| `inference/` | Text generation and interactive model inference. |
| `evaluation/` | Evaluation metrics and model-quality checks. |
| `agents/` | Future assistant and agent orchestration components. |
| `api/` | Authenticated FastAPI chat, conversation, memory, and PostgreSQL persistence. |
| `frontend/` | Reserved placeholder for future frontend work. |
| `helios-frontend/` | React/Vite web client with Keycloak login and chat integration. |
| `configs/` | Reusable model and training settings. |
| `checkpoints/` | Generated model checkpoints; large checkpoint files are ignored by Git. |
| `tests/` | Automated tests for the project. |
| `logs/` | Generated training and application logs. |

The data preparation and inspection scripts are in `data/`; focused pipeline
tests are in `tests/`.

## Dependency notes

`requirements.txt` contains shared project packages, the PostgreSQL driver,
and the FastAPI/Uvicorn API stack. It also includes `httpx2` for FastAPI's
Starlette-compatible test client. PyTorch is installed separately from the
official CPU wheel index via `requirements-torch-cpu.txt` to avoid requiring
an NVIDIA GPU. CPU training is supported, though it will be slower than
training on a compatible GPU. A GPU build requires a supported NVIDIA GPU,
compatible drivers, and a PyTorch build selected for that CUDA version; do
not install one unless your hardware supports it.
